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
- config.py: tunables (reward weights, gentle tol, reward_mode R0..R3,
  settle_angvel, w_upright, obs_object_up, rsi_*, curriculum, grasp pose).
- env.py: Gym env, reward, judging, tracking, RSI (capture/_restore_state).
- train.py: PPO train + curriculum runner (build_cfg, CURRICULA, evaluate_model).
- evaluate.py: reference/reward_check/benchmark/policy/regress/diagnose/gen_rsi.
- README.md: full results + reproduce commands. outputs/: models,logs (gitignored).

## Stages / success
- Stage1: base fixed, learn arm+gripper place (SOLVED 100% from carry pose).
- Stage2: base auto-drives constant speed; learn place-while-moving (IN PROGRESS).
- Stage3: single policy full task (NOT started; gated on Stage2).
- 5 success types in env info: placement / gentle_placement / nonstop_placement
  / gentle_nonstop / whole_task. Gentle = release |vxy|<=0.12, |vz|<=0.10,
  bottom_gap<=0.02, tilt<=20deg, net_slide<=0.02. Validated vs scripted ref
  (scores gentle_nonstop=True, tilt 0deg). Thresholds must NOT be relaxed.

## Reward (config.py reward_mode)
R0 legacy; R1 = big bonuses require GENTLE release (else partial 4, no nonstop
bonus); R2 = R1 + near-target world-horizontal speed penalty (w_vel,vel_tol).
R3 (NEW this round) = R1/R2 gentle logic PLUS a STRUCTURAL gate: `_placed` only
latches when the object is UPRIGHT (tilt<=gentle_tilt_tol_deg=20) AND settled
(angvel<=settle_angvel=0.5 rad/s). A tipped object earns NO place/partial/gentle/
nonstop/goal credit -> closes the tip-and-slide loophole. settle_angvel derived
from scripted ref (settles at angvel ~0.04, final 0.0 rad/s), NOT model-tuned.
Judging uses sim truth; shaped reward uses EE-FK estimate (documented).
R3-O (config obs_object_up) = R3 + ORACLE object up-vector (3 vals, body Z in
world) appended to obs, because base obs has NO object-orientation cue.

## Status (as of HEAD this round)
- regress 18/18 (added R3 checks: tipped-not-placed, tipped-no-credit, upright-
  IS-placed positive control w/ gripper retracted, upright/gentle distinct).
- R3 VALIDATED: tipping model R0 15/15 placed -> R3 0/15; scripted ref R3 all-
  True tilt 0; reward_check R3 ranks upright nonstop #1 (56.3), fast_drop/tip
  now NEGATIVE (-7.2) with ZERO place credit.
- BUG FIXED: rsi_states_path default was "rsi_states.npz" (module dir) but
  gen_rsi saves to outputs/ -> RSI pool loaded EMPTY in prior rounds (RSI never
  actually ran!). Now "outputs/rsi_states.npz" -> pool=130. Explains why past
  RSI on/off showed no difference.
- Training this round (~493k of 500k cap): A(R3,noRSI 98k) 0% but gentle+accurate
  (vxy~0.03, err 0.03) -- learns gentle approach, never completes upright place.
  B(R3,RSI 98k) = FIRST EVER non-zero gentle_nonstop (5% on 20-ep train eval).
  B2(extend B +164k) peaked 10% place/5% g_nonstop @98k then DEGRADED.
  R3-O(fresh init,oracle,RSI 131k) FAILED to bootstrap (err 2.2m, never reaches).
- FINAL EVAL (30 eps, RSI OFF): B and B2 both 0% -- the 5% was lucky RSI-adjacent
  seeds. Diagnosis: policy still CARRIES/places cuboid SIDEWAYS (tilt@release
  89.6 -> settles 90). Accurate xy (err 0.02) but object never upright.

## Interpretation (why still 0% at eval)
R3 correctly refuses the old loophole, so eval score honestly drops to 0 instead
of fake-passing. The remaining blocker is PERCEPTION+HABIT: base obs can't see
tilt, and warm-start inherited the sideways-carry basin. R3-O adds the signal
but needs the APPROACH skill first; fresh init can't learn approach in ~130k.

## Failed approaches (do NOT repeat)
- Plain speed curriculum + coef tuning (~1M): gentle_nonstop 0%.
- Warm-started R1/R2 from fast-drop/tip basin: stuck tipping.
- Fresh init (no warm-start) <=400k: cannot bootstrap the reach/approach.
- R3-O FROM SCRATCH: same bootstrap failure (err 2.2m).

## NEXT (needs a bridge, ask user before long runs; budget this round spent)
The promising recipe is R3 + working-RSI + the oracle obs, but it must INHERIT
the approach. Options: (a) train R3-O warm-started by TRANSFER-ing the R1 base
weights except the input layer (manual partial load, obs 31->34); (b) first
train R3-O approach-only with very high RSI share (0.7-1.0) so most episodes
start already near the table, then anneal RSI down; (c) a brief physics tweak
(longer fingers / higher grasp preload) ONLY if perception+RSI still tip. Keep
R0..R3 comparable (oracle OFF); report R3-O clearly as oracle.

## Models (outputs/, do not overwrite/delete)
- ppo_stage1_joint_s0 (Stage1 100%).
- ppo_stage2_joint_s0 (L4 tips), _R1_s0, _R1_speedcur_s0, _R1_tipfix_s0
  (accurate xy but tips -- best approach base), _R2_E_upright_s0 (tips).
- NEW: _R3_A_norsi_s0, _R3_B_rsi_s0, _R3_B2_rsi_ext_s0 (best R3, still tips at
  eval), _R3_O_oracle_s0 (34-dim obs, failed bootstrap). ppo_stage3_joint_s0.
- run_*.json saved beside each (resolved config + history for repro).

## Ops / token economy
- Run long training DETACHED (Start-Process -WindowStyle Hidden + driver.ps1);
  driver writes outputs/_X.log + outputs/_X_done.txt; logs buffer until exit so
  poll the DONE-marker + python proc count, NOT the log. ~98k/8env ~a few min.
- Sleep in <=115s chunks (tool timeout 120s). Steering auto-loads. /compact,
  /chat resume exist. Update THIS file before compaction/commit (not append).

## Key commands (run from nonstop_placement/, venv = ..\.venv\Scripts\python.exe)
- regress: `python evaluate.py --mode regress`  (expect 18/18)
- reward compare: `python evaluate.py --mode reward_check --arm_control joint --reward_mode R3`
- reference: `python evaluate.py --mode reference --variant nonstop --arm_control joint`
- eval policy: `python evaluate.py --mode policy --model <zip> --stage stage2 --arm_control joint --curr_base_x 1.05 --curr_start_reach 0.85 --speed 0.2 --reward_mode R3 --episodes 30`
- eval R3-O model: add `--run_config outputs/run_<tag>.json` (restores obs_object_up).
- gen RSI states: `python evaluate.py --mode gen_rsi` (-> outputs/rsi_states.npz).
