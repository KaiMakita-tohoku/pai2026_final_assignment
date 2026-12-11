# Non-stop placement with a mobile manipulator (PPO, CPU)

A mobile manipulator carries a grasped cuboid, drives alongside a table, places
the object on a target **without stopping the base**, then continues to a final
goal. Reinforcement learning (PPO) controls the base, arm, and gripper with a
single policy. Everything runs on CPU.

This directory is self-contained. The robot is a compact MJCF built from
primitives (no external meshes), so the whole model is readable in one file.

## Files

| file | role |
|---|---|
| `model.xml`   | MJCF: diff-drive base + 4-DoF arm + parallel gripper, table, object, markers |
| `config.py`   | all tunables: timing, action scaling, thresholds, reward weights, stages |
| `env.py`      | the Gymnasium env (all stages in one class), reward, success/non-stop judging, HUD rendering |
| `train.py`    | PPO training (CPU), stage/condition via CLI args |
| `evaluate.py` | scripted references, reward comparison, CPU benchmark, policy evaluation, videos, plots |
| `outputs/`    | models, videos, plots, logs (git-ignored) |

Stages and experiment conditions are chosen by CLI arguments / `config.py`
fields. No files are duplicated per stage or per reward condition.

## Setup (Python 3.14, CPU only)

```powershell
py -V:3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install mujoco gymnasium numpy "imageio[ffmpeg]" matplotlib
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install stable-baselines3
```

Verified library versions: mujoco 4.1.0, gymnasium 1.4.0, torch 2.15.0+cpu,
stable-baselines3 2.9.2, numpy 2.5.5, imageio 2.38, matplotlib 3.11.

Run all commands below from inside `nonstop_placement/` using the venv python,
e.g. `..\.venv\Scripts\python.exe evaluate.py ...`.

## Task

- **Robot**: differential drive (two driven wheels + one rear caster, rolls
  through wheel/floor contact only). 4-DoF arm (yaw, shoulder, elbow, wrist
  pitch) + parallel-jaw gripper. The object is held by friction/contact only;
  no weld/suction is ever used, during init or learning.
- **Scene (fixed for now)**: rectangular table on the robot's +y side, long
  axis along the drive direction (+x). Object starts grasped. Place target is
  on the table top at `(1.2, 0.52, 0.42)`. Final goal is past the table at
  `(2.6, 0.0)`. Target and goal are known (given as relative coordinates).
- **Initial grasp**: the arm starts in a carry pose, the object is set at the
  grasp center, the gripper closes, and the sim settles 60 physics steps under
  gravity before the episode starts. The grasp survives hard base acceleration
  (verified: object drifts < 0.01 m relative to the EE at 0.58 m/s).

### Observation space (31 dims, realistic sensors only)

Base odometry pose `(x, y, sin yaw, cos yaw)` (4), base velocity `(vx, vy, wz)`
(3), goal relative in base frame (2), target relative in base frame + target
height (3), arm joint angles (4), arm joint velocities (4), FK end-effector
position in base frame (3), Jacobian EE velocity (3), EE→target error (3),
gripper width (1), release latch (1).

Simulator ground-truth object pose/velocity and contact data are used **only**
for initial-state setup, reward/success judging, evaluation, and debugging.
They are never part of the policy observation.

### Action space

- stage1 / stage2: 5 dims = arm (4) + gripper (1).
- stage3: 7 dims = base `(v, w)` (2) + arm (4) + gripper (1).

Arm control mode is selectable (`--arm_control`):
- `workspace` (default for the policy): the 4 arm outputs are EE
  `(dx, dy, dz)` + wrist pitch delta; a damped-least-squares Jacobian step
  turns them into joint targets. Chosen for CPU exploration efficiency.
- `joint`: 4 direct joint-position deltas. Used by the scripted references.

All actions are normalized to `[-1, 1]` and scaled by the limits in
`config.py` (`ee_pos_step`, `ee_pitch_step`, `joint_step`, `grip_rate`,
base `0.5 m/s` / `1.5 rad/s`). Wheel commands are slew-limited so torque is
bounded.

### Reward (per control step, weights in `config.py`)

```
r =  w_place_progress * (prev_obj_target_dist - obj_target_dist)      # before placement only
   + w_place_speed    * (0.3 - min(obj_speed,0.3))/0.3 / control_hz   # only near target
   + w_place_success  * 1[placement succeeds]                         # once
   + w_goal_progress  * (prev_base_goal_dist - base_goal_dist)        # ONLY after placement
   + w_goal_success   * 1[base within goal_radius]                    # once
   - w_collision      * 1[unintended robot collision this step]
   - w_bad_release    * 1[release far / high / object fast]           # once
   - w_drop           * 1[object leaves gripper and falls]            # terminates
   - w_stop           * 1[base slower than non-stop min] (stage3)
   - w_time
```

weights: place_progress 1.0, place_speed 0.5, place_success 20, goal_progress
0.8, goal_success 15, collision 8, bad_release 10, drop 12, stop 0.05,
time 0.02.

Design choices that satisfy the constraints:
- Goal progress/goal success are **gated behind placement** — driving to the
  goal before placing earns nothing (and earns negative place-progress for
  moving away from the target). No reward for skipping placement.
- Placement progress is potential-based on the object→target distance, so
  oscillating back and forth cannot farm reward.
- `place_success` and `goal_success` fire exactly once each.
- A throw/drop is caught by `bad_release` (far/high/fast release) and `drop`,
  and placement success also requires the object to be **settled and supported
  by the table**, not merely at the right spot.
- There is **no explicit base↔arm coordination reward**; the coordinated
  "move arm back while base moves forward" motion emerges from the stable,
  low-object-speed placement objective.

### Success and non-stop definitions

Placement success requires, together: object within `place_xy_tol` (0.06 m)
horizontally and `place_z_tol` (0.05 m) vertically of the target, the object in
contact with (supported by) the table, the gripper physically clear of the
object, and object speed below `settle_speed` (0.05 m/s).

Full task success = placement success AND the base reaches the goal
(`goal_radius` 0.15 m) AND zero unintended collisions during the episode.

**Non-stop** success additionally requires that during the placement interval
the base *translational* speed `|vx, vy|` never drops below `nonstop_min_speed`
(0.08 m/s). Rotation does not count. The placement interval is defined once as:
from when the EE first enters `place_interval_radius` (0.20 m) of the target
until release. `place_success` and non-stop place success are recorded
separately.

## How to run

### Physics / reference checks (Stage 0)

```powershell
# scripted non-stop reference (proves the task is physically feasible)
..\.venv\Scripts\python.exe evaluate.py --mode reference --variant nonstop --arm_control joint --video --plots

# scripted stop-and-place reference (for the final comparison)
..\.venv\Scripts\python.exe evaluate.py --mode reference --variant stop_place --arm_control joint
```

Reference variants: `nonstop`, `stop_place`, `goto_goal`, `pass_only`, `idle`,
`drop_early`, `throw`, `crash`, `ret_crash`, `oscillate`.

### Reward comparison (Section 9)

```powershell
..\.venv\Scripts\python.exe evaluate.py --mode reward_check --arm_control joint
```

Ranks all canonical behaviours by cumulative reward and prints the
per-component breakdown; also writes `outputs/reward_check.json`.

### CPU benchmark (Section 10)

```powershell
..\.venv\Scripts\python.exe evaluate.py --mode benchmark --nenvs 1,2,4,8 --torch_threads 1
```

### Training (short smoke-test budgets shown)

```powershell
..\.venv\Scripts\python.exe train.py --stage stage1 --arm_control joint --nenvs 8 --timesteps 300000 --n_steps 1024 --batch_size 512 --n_epochs 6 --torch_threads 1 --ent_coef 0.03 --plots
..\.venv\Scripts\python.exe train.py --stage stage2 --arm_control joint --speed 0.2 --nenvs 8 --timesteps 300000 --torch_threads 1 --ent_coef 0.02 --plots
..\.venv\Scripts\python.exe train.py --stage stage3 --arm_control joint --nenvs 8 --timesteps 300000 --torch_threads 1 --ent_coef 0.02 --plots
```

Stages 1 and 2 are independent sanity experiments for the environment and
reward; stage3 trains a fresh single policy for the whole task (no freezing or
reuse of stage1/2 policies). Arm control is **joint-space** (`--arm_control
joint`): the workspace/IK mode is numerically unstable near the target (the
Jacobian flips and the EE swings to the wrong side), which prevented learning;
joint control is stable and is now the default for training.

### Policy evaluation (metrics + video + plots)

```powershell
..\.venv\Scripts\python.exe evaluate.py --mode policy --model outputs/ppo_stage1_joint_s0.zip --stage stage1 --arm_control joint --episodes 20 --video --plots
```

Evaluation uses seeds offset from training (`seed + 1000 + episode`).

## Outputs

`reference_*.mp4`, `policy_eval.mp4` (with the on-screen HUD: target, goal,
base speed, placement error, elapsed time, placed/released state, non-stop and
goal status), `*_timeseries.png` (base speed / placement error / EE speed /
gripper opening over time), `train_curve_*.png` (episode reward and rolling
success rates), `reward_check.json`, `benchmark.json`, `policy_eval.json`,
`ppo_*.zip`, `train_log_*.npz`. Use `--cam top` for a top-down view.

## Information separation (observation / reward / judging)

- **Policy observation (31 dims)**: only measurable/estimatable quantities
  (base odometry, joint encoders, FK EE pose, Jacobian EE velocity, gripper
  width, target/goal as known relative coordinates). No simulator object truth.
- **Learning reward**: while the object is grasped, its position/velocity are
  estimated from the EE forward kinematics + the known grasp offset
  (`_obj_est_pos` / `_obj_est_vel`), verified to match truth within ~1 cm. The
  pre-release shaping (place approach, reach bonus, place speed, ready-to-open)
  uses only this estimate. After release these terms stop.
- **Success judging / evaluation**: may use simulator ground-truth object pose,
  velocity and table contacts. Placement success requires the object within
  tolerance, supported by the table, the gripper clear and the object slow, all
  held for `place_hold_steps` (0.3 s), and it is tracked afterwards so a later
  drop or drift clears task success. The one-time success bonus is still only
  awarded once. On real hardware the post-release object state would come from
  an external sensor (camera); this is the one place ground truth is used for a
  signal, and it feeds judging, not shaped reward.

## Results (CPU, 300k steps/stage, net [128,128], n_envs=8)

- **CPU throughput** (training config): n_envs 1/4/8 -> 554 / 773 / 974 PPO
  steps/s. 8 envs is best; 300k steps ~= 5 min/stage.
- **Scripted nonstop reference**: full task + non-stop success, settled error
  0.033 m, base speed >= 0.16 m/s through the placement interval. Proves the
  task is physically feasible.
- **Reward comparison** (cumulative, scripted): nonstop 42.3 (highest) >
  stop_place 41.6 (places but stops, so non-stop flag False) > oscillate -8.6 >
  goto_goal / pass_only -11.5 > drop_early -12.1 > idle -21.6 > crash -25.4 >
  throw -34.4 > ret_crash -1559. Ranking matches the assignment's expectation.
- **Stage 1 (fixed base, arm+gripper, joint control): 100% placement success**
  over 20 eval episodes, mean settled error 0.023 m, 0% dropped. This is a
  learned PPO policy, not scripted. (Goal is unreachable with a fixed base, so
  task/goal success is 0% by design for Stage 1.)
- **Stage 2 (constant 0.2 m/s base)**: 0% placement at 300k. The arm must time
  the reach to the ~2 s window while the base passes the target; harder than
  Stage 1 and not solved in 300k.
- **Stage 3 (single policy, full task)**: 0% placement at 300k. The base learns
  to drive partway (x -> ~0.86 of the way) and reduce the approach error, but
  does not complete approach + place + release in 300k from scratch.

## What made Stage 1 learnable (bottlenecks fixed this round)

1. **Arm servo gains** were too weak; the arm drooped ~0.26 rad under load and
   could not reach the placement pose. Raised the position-servo kp/kv.
2. **Stage-1 target was unreachable** from the origin (1.3 m vs ~0.7 m reach).
   Stage 1 now fixes the base alongside the target (`stage1_base_x`).
3. **Workspace/IK control was unstable** near the target -> switched training to
   joint control.
4. **Approach exploration**: a Stage-1 start curriculum (`stage1_start_reach`)
   begins the arm partway toward the placement pose (carry pose unchanged for
   driving), giving an informative approach gradient.
5. **Gripper-release timing** (the final barrier): the policy never opened the
   gripper because opening was only ever penalized. Added a place-readiness
   open shaping (`w_place_ready_open`, rewards opening only when the EE is at
   the target, low and slow) plus a one-time `w_good_release` bonus. No success
   criterion was relaxed.

## Known issues / next steps

- **Stage 2 and Stage 3 do not place yet at 300k.** They are learning the right
  tendencies (base drives, error decreases) but have not acquired the full
  timed approach+release. The single most promising next step is to carry the
  Stage-1 release skill into Stage 2/3 via the same start-curriculum and a short
  speed/approach curriculum (start slower / nearer, then anneal), and to train
  longer (0.5-1 M steps) once the curriculum is in place. This is a deliberate
  stopping point for review before committing long runs.
- Randomization (stage4) and LiDAR are config switches, off by default, for
  after the fixed-scene single-policy task converges.

