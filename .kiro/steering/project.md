---
inclusion: always
---

# Non-stop placement — project handoff (keep <=150 lines)

Read this + `git status` + last commit diff before resuming. Do NOT re-read all
source or past chat. Details live in `nonstop_placement/README.md` and git log.

## Goal
CPU-only RL (PPO, MuJoCo, SB3) so a mobile manipulator places a grasped cuboid
GENTLY on a table target while the base keeps moving (non-stop), then continues
to a goal. Single Actor; no imitation; no cross-stage weight reuse; friction
grasp only (no weld). Current focus: **Stage 2 gentle non-stop at 0.20 m/s**.

## Files (6 + this)
- model.xml: diff-drive base + 4-DoF arm + parallel gripper, table, object.
- config.py: all tunables (reward weights, gentle tol, reward_mode R0/R1/R2,
  curriculum fields, grasp pose).
- env.py: Gym env, reward, judging, tracking, RSI (to add).
- train.py: PPO train + curriculum runner (build_cfg, CURRICULA, evaluate_model).
- evaluate.py: reference/reward_check/benchmark/policy/regress/diagnose modes.
- README.md: full results + reproduce commands. outputs/: models,logs (gitignored).

## Stages / success
- Stage1: base fixed, learn arm+gripper place (SOLVED 100% from carry pose).
- Stage2: base auto-drives constant speed; learn arm+gripper place-while-moving.
- Stage3: single policy full task (NOT started; gated on Stage2).
- 5 success types in env info: placement / gentle_placement / nonstop_placement
  / gentle_nonstop / whole_task. Gentle = release |vxy|<=0.12, |vz|<=0.10,
  bottom_gap<=0.02, tilt<=20deg, net_slide<=0.02 (validated vs scripted ref,
  which scores gentle_nonstop=True). Thresholds must NOT be relaxed to pass.

## Reward (config.py reward_mode)
R0 legacy; R1 = big bonuses require GENTLE release (else partial 4, no nonstop
bonus) + good_release graded by quality; R2 = R1 + near-target world-horizontal
speed penalty (w_vel,vel_tol). w_release_tip = one-time cost for tipping/fast
release (R1/R2). w_nonstop_bonus one-time (placed AND interval stayed >=0.08).
Judging uses sim truth; shaped reward uses EE-FK estimate (documented).

## Status (as of commit HEAD this round)
- Impl fixes DONE (regress 13/13): promotion gating default-on (--allow_skip),
  strict rollout-aware budget, per-interval slide metrics, split/deferred gentle
  bonus, estimated tilt/gap for shaped reward, RSI (exact restore, no past
  reward), gen_rsi mode, best-model tiebreak fix, dense upright shaping.
- CAUSE: object TILT at release is the persistent blocker. Velocity & slide are
  solvable; a controlled IK descent keeps tilt<=10deg (so learnable), BUT PPO
  consistently converges to a TIPPING placement (object ends flat, tilt=90) that
  still lands in xy-tolerance. Holds across R1/R2, RSI on/off, warm/fresh init,
  and with dense upright shaping. Fresh-init (D) could not even bootstrap place.
- Budget this round ~972k of 1M (A/B/C 300k, D 410k, E 262k). Gentle_nonstop
  still 0/30. Best models place+nonstop=100% but tip the object.
- NEXT (needs new approach, not more coef tuning): the tip-and-slide solution is
  a reward loophole -> require UPRIGHT+still as a hard gate on ANY placement
  credit (not just gentle), or add object-upright to success-interval tracking
  so tipping can't earn place_partial; consider a brief physics change (higher
  grasp preload / finger length) only if reward cannot separate it. Ask user
  before more long runs (budget reached).

## Failed approaches (do NOT repeat)
- Plain speed curriculum + reward-coef tuning: ~1M transitions, gentle_nonstop
  still 0%. Do not just re-run speed curricula or bump coefficients.
- Warm-started R1/R2 from the fast-drop/tip basin stays stuck.

## Models (outputs/, do not overwrite/delete)
- ppo_stage1_joint_s0.zip (Stage1 100%).
- ppo_stage2_joint_s0.zip (L4, tips object), ppo_stage2_joint_R1_s0.zip,
  ppo_stage2_joint_R1_speedcur_s0.zip, ppo_stage2_joint_R1_tipfix_s0.zip.
- R2/R2-strong from 2 rounds ago were deleted = UNAVAILABLE (do not fabricate).

## Current plan = Reference State Initialization (RSI)
Seed PPO episodes from scripted set-down physical states (approach/track/descend
/pre-contact/pre-release) to teach pre-contact speed control. RSI = init only;
NO imitation, no action blending, no reference tracking reward, no success
reward at RSI start. Anneal RSI share 30->50->75->100%. Final eval = normal
start, RSI OFF. Compare A(improved reward,no RSI) B(current reward,RSI)
C(improved reward,RSI), 100k each then extend the promising one. Budget: <=1M
real transitions total, truncate to rollout size, STOP if none improve.

## Work order (section 12 of brief)
1 project.md 2 diff 3 fix impl 4 regress 5 cause-analysis latest policy+ref
6 reward fix 7 RSI impl 8 RSI restore test 9 reward compare 10 A/B/C 100k
11 extend promising 12 final eval 13 README+project.md 14 commit/push.
NEXT: step 3 (impl fixes: default stop_on_fail, strict budget, slide-interval
metrics, delayed/partial gentle bonus, truth/estimate split in release quality).

## Ops / token economy
- Run long training DETACHED (Start-Process, redirect to outputs/_*.log); poll
  at multi-minute intervals, read only the summary. No tight log polling.
- Steering auto-loads (.kiro default agent). /compact and /chat resume exist.
- Update THIS file before compaction/session switch/commit. Keep it current,
  not append-only. 6-file code structure fixed; only project.md added.

## Key commands (run from nonstop_placement/, venv = ..\.venv\Scripts\python.exe)
- regress: `python evaluate.py --mode regress`
- reward compare: `python evaluate.py --mode reward_check --arm_control joint --reward_mode R1`
- reference: `python evaluate.py --mode reference --variant nonstop --arm_control joint`
- benchmark n_envs: `python evaluate.py --mode benchmark --nenvs 1,4,8 --torch_threads 1`
- eval policy: `python evaluate.py --mode policy --model <zip> --stage stage2 --arm_control joint --curr_base_x 1.05 --curr_start_reach 0.85 --speed 0.2 --reward_mode R1 --episodes 30`
