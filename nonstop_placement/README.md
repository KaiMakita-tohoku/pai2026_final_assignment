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

**Exception (R3-O, opt-in):** setting `obs_object_up=True` (CLI `--obs_object_up`)
appends the object's world up-vector (3 dims, obs -> 34), an **oracle** signal
added because the base observation above has no object-orientation cue. It is OFF
for R0..R3 so those stay comparable, and is clearly labelled an oracle wherever
it is used.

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
per-component breakdown; also writes `outputs/reward_check.json`. Use
`--reward_mode R0|R1|R2` to compare reward modes.

### Regression tests and diagnostics

```powershell
..\.venv\Scripts\python.exe evaluate.py --mode regress
..\.venv\Scripts\python.exe evaluate.py --mode diagnose --model outputs/ppo_stage2_joint_R1_s0.zip --stage stage2 --arm_control joint --curr_base_x 1.05 --curr_start_reach 0.85 --speed 0.2 --reward_mode R1
```

`regress` runs the implementation checks (reward-mode propagation, gentle vs
drop, tilted bottom height, world velocity, promotion gating, strict budget,
RSI restore + no-reward-leak, scripted-reference physics, collision typing).
`diagnose` compares retract variants around the release for slide-cause analysis.

### RSI (Reference State Initialization)

```powershell
# generate the reference-state pool (once) -> outputs/rsi_states.npz
..\.venv\Scripts\python.exe evaluate.py --mode gen_rsi --rsi_seeds 10 --rsi_max 300
# train with RSI seeding (rsi_prob in (0,1]); final eval must use rsi_prob=0
..\.venv\Scripts\python.exe train.py --stage stage2 --arm_control joint --reward_mode R2 --rsi_prob 0.4 --init_model outputs/ppo_stage2_joint_R1_tipfix_s0.zip --curr_base_x 1.05 --curr_start_reach 0.85 --speed 0.2 --nenvs 8 --torch_threads 1 --timesteps 250000 --promote_metric gentle_nonstop_rate --exp_id E_upright
```

### CPU benchmark (Section 10)

```powershell
..\.venv\Scripts\python.exe evaluate.py --mode benchmark --nenvs 1,2,4,8 --torch_threads 1
```

### Training

Curriculum training (recommended) — one continuously-updated policy per stage,
auto-promoting a Level when place-success >= 80% on two consecutive 20-episode
evals; the best model across Levels is kept:

```powershell
..\.venv\Scripts\python.exe train.py --stage stage1 --curriculum --arm_control joint --nenvs 8 --torch_threads 1 --ent_coef 0.02 --level_budget 45000 --level_chunk 15000 --eval_eps 20 --promote_thresh 0.8 --train_jitter_reach 0.06 --seed 0 --plots
..\.venv\Scripts\python.exe train.py --stage stage2 --curriculum --arm_control joint --nenvs 8 --torch_threads 1 --ent_coef 0.02 --level_budget 80000 --level_chunk 20000 --eval_eps 20 --promote_thresh 0.8 --train_jitter_reach 0.05 --seed 0 --plots
```

Curriculum Level tables live in the `CURRICULA` dict in `train.py` (data, not
code). The start conditions each Level sets are config fields read by `env.py`
(`curr_start_reach`, `curr_base_x`, `stage2_speed`); one env serves every Level.

Single-condition training (no curriculum) for probing a fixed setting:

```powershell
..\.venv\Scripts\python.exe train.py --stage stage1 --arm_control joint --nenvs 8 --timesteps 120000 --torch_threads 1 --ent_coef 0.02 --seed 0 --curr_start_reach 0.0
```

Stages 1/2/3 are independent policies (no weight reuse across stages; curriculum
continual learning is only within a stage). Arm control is **joint-space**: the
workspace/IK mode is numerically unstable near the target (the Jacobian flips
and the EE swings to the wrong side), which prevented learning.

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

## Results (CPU, joint control, net [128,128], n_envs=8, gamma=0.99)

Success conditions differ per stage: **Stage 1** = stable placement + gripper
clear (goal excluded, base fixed); **Stage 2** = placement while the base
drives at constant speed (non-stop if the base stays >= 0.08 m/s through the
placement interval); **Stage 3** = full single-policy task incl. goal.

- **CPU throughput**: ~900-970 PPO steps/s at n_envs=8 when the machine is
  idle (drops to ~350 under contention). 300k steps ~= 5-10 min.
- **Scripted nonstop reference**: full task + non-stop success, settled error
  0.033 m, base speed >= 0.16 m/s through the interval. Task is feasible.
- **Reward comparison** (cumulative / gamma-discounted, scripted): nonstop
  52.9 / 11.5 (highest) > stop_place 42.2 / 8.8 (places but stops -> non-stop
  flag False) > low_speed 14.9 > ret_crash 1.5 > ready_dwell -7.2 > throw -9.0
  > oscillate -9.7 > goto_goal/pass_only -11.9 > drop_early -12.2 >
  grip_flicker -21.8 > idle -22.2. Non-stop now clearly beats stop-and-place
  (one-time `w_nonstop_bonus`); reward-hacking probes (dwell/flicker) are
  clearly negative; no shaping is earned after release.
- **Stage 1 (fixed base, from the NORMAL carry pose, curr_start_reach=0.0):
  100% placement** (30/30, fixed and +/-0.1 jittered starts), mean settled
  error 0.024 m, release speed ~0 m/s, 0% dropped. Learned via the 9-level
  reach curriculum (0.95 -> 0.0) in ~285k steps. A learned PPO policy, not
  scripted. This fixes the prior "reach=0.95 only" limitation.
- **Stage 2 (constant speed, near-ready start): 100% place AND 100% non-stop
  at the target 0.20 m/s** (30/30), min forward speed in the interval
  +0.094 m/s (no reversing/oscillation), settled error 0.046 m. Achieved by a
  speed-first curriculum (0.05 -> 0.20 m/s at a near-target start). **Caveat:**
  from the near-ready start the policy releases almost immediately as it passes
  (object speed ~0.63 m/s at release, so the `bad_release` penalty fires); the
  object still settles in tolerance, but this is a fast "drop-as-you-pass", not
  a gentle place. The harder Stage-2 levels (base start moved back to the
  origin + full carry pose) are NOT solved within budget.
- **Stage 3**: not run to completion this round (per the instruction to prefer
  Stage 2 and not start long Stage-3 training until Stage 2 is solved at the
  normal condition).

## Gentle non-stop placement (quality of the release)

The Stage-2 non-stop placement above releases the object **while it is still
moving** (fast "drop as you pass"), not a gentle set-down. This round added the
analysis, criteria and reward machinery to fix that, and measured how far PPO
gets.

- **L4 fast-drop diagnosis**: the object detaches at step 1 with world speed
  ~0.63 m/s, decomposed as |vxy|=0.33 and **|vz|=0.54 (a downward drop)**; tilt
  rises 9 deg -> 49 deg. The `bad_release` penalty (-10) fires on all 30/30
  episodes, yet R0 still awards place_success (+20) and nonstop_bonus (+10), so
  under R0 the fast drop nets +33 and is reward-optimal. This is the integrity
  gap.
- **Gentle criteria (5 distinct success types)**: `placement`,
  `gentle_placement`, `nonstop_placement`, `gentle_nonstop`, `whole_task`.
  Gentle adds, to the legacy placement test: release |vxy| <= 0.12, |vz| <=
  0.10 m/s, object bottom within 0.02 m of the table, tilt <= 20 deg, and
  slide after contact <= 0.02 m. **Thresholds were validated against the
  scripted reference** (it releases at |vxy|~0.10, |vz|~0.04, gap ~0.005,
  tilt ~11 deg, slide ~0.003 -> gentle_nonstop True), not tuned to results.
- **Reward modes** (switch `reward_mode` / `--reward_mode`): R0 = legacy;
  R1 = the big one-time bonuses require a gentle release, else only partial
  credit (w_place_partial=4) and no non-stop bonus; R2 = R1 + a near-target
  penalty on the estimated object's world horizontal speed. Verified the L4
  fast-drop earns +33 under R0 but only +7.4 under R1/R2, while a gentle place
  earns ~+52 -- fast dropping is no longer advantaged.
- **Training result (from the L4 weights, 150k-300k each)**: no run reached
  `gentle_nonstop` success, but R1 came close: place 30/30, nonstop 30/30, and
  release |vxy|=0.082, |vz|=0.087, gap=0.006 m, tilt=15.4 deg -- **four of the
  five gentle conditions pass**; only **slide = 0.046 m (> 0.02)** fails (the
  object is released slowly but still has some horizontal motion and slides).
  R2 variants instead set the object down flat (gap/vz/tilt/slide all tiny) but
  release while still moving horizontally (|vxy|~0.20). Neither learned the
  velocity-cancelling arm retraction.
- **Action-space feasibility (Section 8)**: confirmed the arm CAN cancel the
  base velocity -- at the placement pose the Jacobian gives up to ~1.19 m/s of
  backward EE world velocity (the base is 0.2 m/s), joint-rate limit 2.4 rad/s.
  So gentle non-stop is physically representable in the current joint action
  space; the gap is exploration, not actuation. The scripted reference
  achieves gentle_nonstop, confirming feasibility.

## Code-review fixes and corrected findings (latest round)

A code review found several implementation bugs that had made the earlier
Stage-2 numbers unreliable. All were fixed and gated by a regression suite
(`python evaluate.py --mode regress`, 9/9 passing):

- **Object velocity was measured wrong.** `_obj_vel` used `data.cvel` (a
  com-frame spatial velocity), not the world-frame object-centre velocity.
  Switched to `mj_objectVelocity(..., flg_local=0)` and validated it against
  finite-differencing the object position (agree at release/settle). The old
  measurement had *overstated* the fast-drop release speed (0.33/0.54) and
  mis-scored release quality.
- **The prior "non-stop placement" was knocking the object over.** With the
  corrected velocity and a tilt-aware judge, the old L4/speed models are seen
  to release the object while it is already tipping (tilt 9deg -> 93deg BEFORE
  the gripper clears); it lands on its side. So the earlier "100% non-stop
  placement" was NOT a valid upright placement. Reported honestly.
- **Curriculum ignored the reward mode.** `train_curriculum` built its Config
  without `reward_mode` / `w_vel` / `vel_tol`. Unified all Config construction
  in `build_cfg()` so training and curriculum use identical settings; each
  Level prints its resolved settings.
- **Promotion/best-model was hardcoded to `place_rate`.** Now uses
  `--promote_metric` (e.g. `gentle_nonstop_rate`); a Level is promoted only on
  two consecutive evals >= threshold on that metric. 0% gentle_nonstop no
  longer promotes.
- **Step budget was approximate.** Training now counts real `num_timesteps`
  deltas and enforces a global curriculum budget; rollout rounding is reported.
- **Model overwrite risk.** `--exp_id` tags output files; a `run_*.json` stores
  the resolved Config + PPO hyperparameters for exact re-evaluation.
- **Physics judging hardened**: true lowest-corner height for a tilted object
  (not centre-minus-half); `_gripper_clear` requires a geometric clearance (not
  just "contact gone this step"); post-release finger/arm pushes on the placed
  object are no longer exempted as "grasp"; per-step event timeline (open-cmd,
  contact-gone, first-contact, detach, settle) and several slide metrics
  (max / path / net / post-settle); post-placement re-evaluation revokes the
  gentle flag if the object later slides, topples or falls.
- **Reward integrity (Section 7.2/7.4)**: in R1/R2 `good_release` is now graded
  by release quality (estimated vxy/vz + geometric gap/tilt, aligned with the
  gentle tolerances) and a one-time `w_release_tip` cost makes a tipping/fast
  release net-negative. R0 is left as the legacy baseline for comparison.

**Re-evaluation under corrected judging** (fixed + jittered 30 eps): old L4 and
R1 both score gentle_placement = 0 (L4 tips the object; R1 releases gently but
misses the placement tolerance / slides). The scripted reference still scores
gentle_nonstop = True (release vxy 0.014, vz 0.013, slide 0.003), confirming the
task is feasible and the thresholds are calibrated to it. R2/R2-strong models
from the previous round were deleted earlier and are reported as unavailable,
not reconstructed from memory.

**Speed curriculum under corrected R1** (near start, 0.10 -> 0.20 m/s, 819k
real transitions): reaches place = 100% and nonstop = 100% at every speed up to
0.20 m/s, but gentle = 0% throughout -- it still tips. Adding the `w_release_tip`
cost and continuing 197k more drove the release velocity into the gentle range
(vxy ~0.04, vz ~0.03) but the object still **slides ~0.07 m** after the faster
approach, so gentle_placement stays 0%. Total real transitions this round
~1.0 M (the budget cap). **Gentle non-stop placement is therefore still not
learned by PPO; the remaining failing condition is post-contact slide.**

## What worked (this round)

1. **Non-stop vs stop reward gap**: added a one-time `w_nonstop_bonus` (10),
   paid only when a placement succeeds AND the base never dropped below the
   non-stop speed in the interval. Non-stop now scores 52.9 vs stop 42.2.
2. **Collision mode**: added `collision_mode` ("per_step" vs "terminate").
   terminate = one-time `w_collision` + end episode; `w_collision` (8) exceeds
   the worst-case whole-episode time penalty (6.4) so crashing early is never a
   cheap escape, and no remaining-time term is added (which had over-scared the
   policy away from the table).
3. **Broke the "hover closed" local optimum** that blocked placement below
   reach 0.95: reduced the per-step parking shaping (reach/place_speed 0.5 ->
   0.15 so idling near the target is net-negative), and added two gated
   gradients -- `w_descend` (potential-based pull of the held object down to
   the rest height when xy-aligned) and `w_open_action` (reward a commanded
   open action when aligned and not-high). Both gated to the safe-release
   region; they cannot farm or cause a bad release, and the reward ranking is
   preserved. These let Stage 1 learn from the full carry pose.
4. **Curriculum + best-model capture**: train.py runs a stage's Levels on one
   continually-updated policy, promotes on 2 consecutive >=80% evals, and keeps
   the best model across Levels so a transient peak is not lost to later drift.

## Known issues / next steps
## RSI round (latest): tilt is the blocker

This round added Reference State Initialization and more implementation fixes
(all gated by `--mode regress`, now **13/13**). Key outcomes:

- **Implementation**: curriculum promotion gates by default (an unsolved Level
  stops the run; `--allow_skip` to override); strict rollout-aware budget (never
  exceeds the per-level/global cap); per-interval slide metrics
  (contact->open->detach->settle->end); the gentle bonus is **split** -- part at
  settle, the rest deferred until the object stays gently placed; shaped-reward
  tilt/gap now come from the EE pose + known grasp geometry (estimate), with
  object truth confined to the success judge; a best-model tiebreak bug (a
  non-releasing checkpoint could win) was fixed; a dense **upright** shaping term
  was added.
- **RSI** (`env.capture_state`/`_restore_state`, `evaluate.py --mode gen_rsi`):
  snapshots the scripted reference's pre-contact / pre-release physical states
  (MuJoCo full state + env internals) and restores them to seed episodes. Verified
  exact (replay object-position error ~1e-11 m) and granting **no** past success
  reward. Used only to initialise; never as an action source.
- **Comparison A/B/C/D/E** (~0.97 M real transitions total, the ~1 M cap):
  A (R2,no RSI), B (R1,RSI), C (R2,RSI), E (R2,RSI,warm,+upright) all reach
  place=100% and nonstop=100% at 0.2 m/s and push release velocity/slide into
  the gentle range at times, but **gentle_nonstop stays 0%**. D (R2,RSI from
  random init) could not even bootstrap placement in 400k.
- **Root cause (measured)**: the final models release with the object **tilted
  ~90 deg (lying on its side)** -- `tilt` (and the resulting slide) is the sole
  failing gentle sub-condition; vxy/vz/gap are satisfied. A controlled IK descent
  keeps tilt <= 10 deg, so an upright placement is physically possible, but PPO
  consistently converges to a **tip-the-object-and-slide-it-flat** placement that
  still lands inside the xy tolerance -- a reward loophole that even dense upright
  shaping did not close.

## R3 round (current): structural upright gate closes the loophole; perception + warm-start habit remain

This round added **R3** (a structural reward fix), fixed an RSI path bug, and ran
R3 A/B + an oracle variant. All checks are gated by `--mode regress`, now **18/18**.

- **R3 reward** (`reward_mode="R3"`): placement (`_placed`) now latches only when
  the object is **upright** (tilt <= `gentle_tilt_tol_deg` = 20 deg) **and
  settled** (angular speed <= `settle_angvel` = 0.5 rad/s). A tipped object earns
  **zero** place / partial / gentle / nonstop / goal credit, so the previous
  tip-and-slide-flat loophole pays nothing. `settle_angvel` is taken from the
  scripted reference (settles at ~0.04 rad/s, final 0.0), not tuned to a model.
  R0/R1/R2 are unchanged for comparison. New info flags:
  `legacy_placement_success` (position/settle only), `upright_placement_success`,
  `obj_tilt`.
- **R3 validated**: a known tipping model that scored 15/15 `legacy` placements
  under R0 scores **0/15** under R3; the scripted reference still scores all-True
  (tilt 0 deg). `reward_check --reward_mode R3` ranks the upright non-stop set-down
  **first** (undiscounted 56.3) while the `fast_drop`/tip variant goes **negative**
  (-7.2) with zero place credit.
- **RSI path bug fixed**: `rsi_states_path` defaulted to the module directory, but
  `gen_rsi` writes to `outputs/`, so the RSI pool had been loading **empty** in
  prior rounds -- RSI had never actually run. Corrected to `outputs/rsi_states.npz`
  (pool = 130). This explains why earlier "RSI on/off" showed no difference.
- **Training (~493k of the 500k cap this round)**:
  - **A** (R3, no RSI, warm-start, 98k): 0% placement, but the policy learns a
    **gentle, accurate** approach (release vxy ~0.03, xy error 0.03 m). It no
    longer tips fast -- it simply never completes an upright set-down.
  - **B** (R3, RSI 0.3, warm-start, 98k): the **first non-zero gentle_nonstop in
    the project** -- 5% on the 20-episode training eval.
  - **B2** (extend B, +164k): peaked at 10% place / 5% gentle_nonstop at 98k, then
    **degraded** (PPO wobbled off the shallow optimum; no consolidation).
  - **R3-O** (fresh init, oracle obs, RSI 0.4, 131k): failed to bootstrap
    (xy error ~2.2 m -- never reaches the table), consistent with earlier
    fresh-init failures.
- **Final evaluation (30 episodes, RSI OFF)**: B and B2 both score **0%**; the 5%
  came from a few RSI-adjacent seeds, not a robust policy. Per-episode diagnosis:
  the object tilt at release is **89.6 deg and settles at 90 deg** -- the policy
  places/carries the cuboid **on its side**. xy accuracy is good (0.02 m); the
  object is simply never upright. The `tilt` interval begins before detachment
  (interval C), matching last round's finding.

### Interpretation
R3 behaves exactly as designed: it refuses the old loophole, so the *honest*
score drops from a fake pass to 0 rather than crediting a tipped object. The
remaining blocker is **perception plus an inherited habit**: the base observation
contains no object-orientation cue, so the policy cannot perceive tilt, and
warm-starting locked in the sideways-carry basin. The oracle variant **R3-O**
(config `obs_object_up` -> append the object world up-vector, clearly labelled an
oracle) adds the missing signal, but fresh init cannot first learn the approach
within budget.

## Known issues / next steps

- **Gentle non-stop placement is not yet solved at eval (0% over 30 RSI-off
  episodes).** The structural cause is now separated from the loophole: with R3,
  a tipped placement earns nothing, so the policy must genuinely set the object
  down upright, which it has not learned. The two remaining obstacles are
  perception (base obs is tilt-blind) and the warm-start habit (sideways carry).
- **Recommended next recipe** (needs a go-ahead; this round's 500k budget is
  spent): R3 + working RSI + the oracle obs, but made to **inherit the approach**
  rather than learn it from scratch. Options, in order of preference:
  1. Transfer the R1 base weights into an R3-O policy **except the input layer**
     (manual partial load, obs 31 -> 34), so the approach skill carries over and
     only the first layer adapts to the extra up-vector.
  2. Train R3-O approach-first with a **high RSI share** (0.7-1.0) so most
     episodes start already near the table, then anneal RSI down.
  3. Only if perception + RSI still tip: a small **physics** change (longer
     fingers / higher grasp preload) so a tilted set-down is physically
     disfavoured. Keep R0..R3 comparable (oracle OFF) and label R3-O as oracle.
- The object is physically placeable gently (the scripted reference does it at
  0.2 m/s and keeps tilt <= 11 deg throughout), so the gap is exploration /
  perception / credit assignment, not actuation.
- Stage 2 from the full carry pose / origin start, Stage 3 (single full policy),
  and stage4 randomization / LiDAR remain for after gentle non-stop is solved at
  the near-start 0.2 m/s condition. Per the budget rule, Stage 3 was not run.
- **CPU timing caveat**: long runs must be detached; redirected logs buffer until
  process exit, so poll the done-marker + python process count, not the log.


