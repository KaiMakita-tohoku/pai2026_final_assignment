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
..\.venv\Scripts\python.exe train.py --stage stage1 --arm_control workspace --nenvs 8 --timesteps 20000 --torch_threads 1 --plots
..\.venv\Scripts\python.exe train.py --stage stage2 --arm_control workspace --speed 0.2 --nenvs 8 --timesteps 20000 --torch_threads 1 --plots
..\.venv\Scripts\python.exe train.py --stage stage3 --arm_control workspace --nenvs 8 --timesteps 24000 --torch_threads 1 --plots
```

Stages 1 and 2 are independent sanity experiments for the environment and
reward; stage3 trains a fresh single policy for the whole task (no freezing or
reuse of stage1/2 policies).

### Policy evaluation (metrics + video + plots)

```powershell
..\.venv\Scripts\python.exe evaluate.py --mode policy --model outputs/ppo_stage3_workspace_s0.zip --stage stage3 --arm_control workspace --episodes 20 --video --plots
```

Evaluation uses seeds offset from training (`seed + 1000 + episode`).

## Outputs

`reference_*.mp4`, `policy_eval.mp4` (with the on-screen HUD: target, goal,
base speed, placement error, elapsed time, placed/released state, non-stop and
goal status), `*_timeseries.png` (base speed / placement error / EE speed /
gripper opening over time), `train_curve_*.png` (episode reward and rolling
success rates), `reward_check.json`, `benchmark.json`, `policy_eval.json`,
`ppo_*.zip`, `train_log_*.npz`. Use `--cam top` for a top-down view.

## Status / known issues

- The scripted **non-stop reference achieves full non-stop task success** with
  settled placement error ≈ 0.046 m and base speed ≥ 0.16 m/s throughout the
  placement interval — the task is physically feasible on this robot.
- The scripted **stop_place reference** places correctly but currently trips
  the collision flag with a brief palm/table graze during its full descent, so
  it is scored as `task_success=false` while still placing successfully. This
  is a strictness artifact of the collision checker, documented rather than
  hidden by weakening the success condition.
- Randomization (stage4) and LiDAR are implemented as config switches but off
  by default; they are intended for after the fixed-scene task converges.
