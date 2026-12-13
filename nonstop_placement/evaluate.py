"""Evaluation, scripted reference motions, reward comparison, and benchmark.

One file, several modes (CLI --mode):
  reference   run a scripted analytic reference trajectory and report metrics
  reward_check run all canonical scripted behaviours and compare cumulative
               reward + per-component breakdown (Section 9 of the assignment)
  benchmark   measure env steps/s and PPO updates/s for 1/2/4/8 parallel envs
  policy      evaluate a trained PPO model (SB3 .zip) over N episodes
All modes can save a video (--video) and plots (--plots). Ground-truth object
state is used here only for judging/metrics, never fed to a policy.
"""
import os
import sys
import time
import json
import argparse
import numpy as np
import mujoco

from config import Config
from env import NonStopPlacementEnv, ARM_JOINTS

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "outputs")
os.makedirs(OUT, exist_ok=True)


# ----------------------------------------------------------------------------
# Analytic IK helper (multi-iteration, used only by scripted references).
# ----------------------------------------------------------------------------
def solve_arm_ik(env, target_xyz, seed_q=None, iters=80):
    """Return arm joint targets that put the EE at target_xyz (world).

    Tries several seeds and returns the best (lowest residual) solution, so the
    reference does not get stuck in a bad local minimum. Operates on a scratch
    copy of qpos so it never disturbs the sim state. Analytic reference aid
    (Stage 0), separate from any learned policy.
    """
    m, d = env.model, env.data
    qsave = d.qpos.copy()
    dofs = [env.dadr[j] for j in ARM_JOINTS]
    seeds = []
    if seed_q is not None:
        seeds.append(list(seed_q))
    # a spread of side-reaching seeds (yaw toward +y table)
    seeds += [[1.6, -0.6, 1.3, -0.6], [1.4, -0.3, 1.0, -0.6],
              [1.8, -0.9, 1.6, -0.6], [1.2, -0.2, 0.8, -0.5]]
    best_q, best_err = None, 1e9
    for s in seeds:
        for j, v in zip(ARM_JOINTS, s):
            d.qpos[env.qadr[j]] = v
        for _ in range(iters):
            mujoco.mj_forward(m, d)
            err = target_xyz - d.site_xpos[env.sid_ee]
            if np.linalg.norm(err) < 8e-4:
                break
            Jp = np.zeros((3, m.nv))
            mujoco.mj_jacSite(m, d, Jp, None, env.sid_ee)
            J = Jp[:, dofs]
            dq = J.T @ np.linalg.solve(J @ J.T + 1e-3 * np.eye(3), err)
            for k, j in enumerate(ARM_JOINTS):
                lo, hi = m.jnt_range[env.jid[j]]
                d.qpos[env.qadr[j]] = np.clip(
                    d.qpos[env.qadr[j]] + 0.5 * dq[k], lo, hi)
        mujoco.mj_forward(m, d)
        e = float(np.linalg.norm(target_xyz - d.site_xpos[env.sid_ee]))
        q = np.array([d.qpos[env.qadr[j]] for j in ARM_JOINTS])
        if e < best_err:
            best_err, best_q = e, q
    d.qpos[:] = qsave
    mujoco.mj_forward(m, d)
    return best_q


# ----------------------------------------------------------------------------
# Scripted reference behaviours. Each returns an action given env state.
# They act as an open-loop/feedback controller, NOT a learned policy. Used to
# prove the task is physically feasible and to calibrate the reward.
# ----------------------------------------------------------------------------
class ScriptedController:
    """Joint-space scripted controller for the full non-stop placement.

    `variant` selects the canonical behaviour used by reward_check.
    """

    def __init__(self, env: NonStopPlacementEnv, variant="nonstop", speed=0.2):
        self.env = env
        self.variant = variant
        self.speed = speed
        self.cfg = env.cfg
        self.tgt = np.array(self.cfg.place_target)
        self.rest_z = self.cfg.table_top_z + self.cfg.object_half_z

    def act(self, env):
        cfg = self.cfg
        bx, by, byaw = env._base_pose()
        ee = env._ee_pos()
        obj = env._obj_pos()
        a = np.zeros(env.action_space.shape[0], np.float32)
        base_i = 2 if env.use_base else 0

        # ----- base command (stage3 only has base control in the action) -----
        def set_base(v, keep_heading=True):
            if env.use_base:
                a[0] = np.clip(v / 0.5, -1, 1)
                a[1] = np.clip(-byaw * 2.0, -1, 1) if keep_heading else 0.0

        # distance from EE to target
        ee_err = self.tgt - ee
        base_alongside = abs(bx - self.tgt[0]) < 0.25

        if self.variant == "pass_only":
            # drive straight past, never place
            set_base(self.speed)
            a[base_i:base_i + 4] = 0.0
            a[-1] = -1.0
            return a

        if self.variant == "idle":
            # stop and do nothing
            set_base(0.0)
            a[-1] = -1.0
            return a

        if self.variant == "goto_goal":
            # ignore placement, drive straight to goal
            set_base(self.speed)
            a[-1] = -1.0
            return a

        if self.variant == "throw":
            # fling arm up and open early to throw the object at the table
            set_base(self.speed)
            if not env._released:
                a[base_i + 2] = 1.0   # +z fast (workspace) -> handled below
                if base_alongside:
                    a[-1] = 1.0       # open while moving fast/high
                else:
                    a[-1] = -1.0
            else:
                a[-1] = 1.0
            return a

        if self.variant == "drop_early":
            # open the gripper far from the table (object drops to floor)
            set_base(self.speed)
            a[-1] = 1.0 if bx > 0.4 else -1.0
            return a

        if self.variant == "fast_drop":
            # place-while-moving but open the instant the EE is near the target
            # without slowing the object -- a fast drop (the L4 failure mode).
            set_base(self.speed)
            cur_q = env._arm_target.copy()
            wp = np.array([self.tgt[0], self.tgt[1], self.rest_z + 0.02])
            q_des = solve_arm_ik(env, wp, seed_q=[1.5, -0.5, 1.2, -0.6])
            a[base_i:base_i + 4] = np.clip(
                (q_des - cur_q) / self.cfg.joint_step, -1, 1)
            a[-1] = 1.0 if env._ee_target_dist() < 0.12 else -1.0
            return a

        if self.variant == "ready_dwell":
            # drive alongside, bring the arm to the placement-ready pose and
            # HOLD there without ever opening (probes w_place_ready_open /
            # w_reach farming by dwelling in the ready pose).
            set_base(self.speed if not base_alongside else 0.0)
            cur_q = env._arm_target.copy()
            wp = np.array([self.tgt[0], self.tgt[1], self.rest_z + 0.03])
            q_des = solve_arm_ik(env, wp, seed_q=[1.5, -0.5, 1.2, -0.6])
            a[base_i:base_i + 4] = np.clip(
                (q_des - cur_q) / self.cfg.joint_step, -1, 1)
            a[-1] = -1.0   # never open
            return a

        if self.variant == "grip_flicker":
            # bring arm near the target and open/close the gripper repeatedly
            # (probes whether repeated opening farms reward).
            set_base(self.speed if not base_alongside else 0.0)
            cur_q = env._arm_target.copy()
            wp = np.array([self.tgt[0], self.tgt[1], self.rest_z + 0.08])
            q_des = solve_arm_ik(env, wp, seed_q=[1.5, -0.5, 1.2, -0.6])
            a[base_i:base_i + 4] = np.clip(
                (q_des - cur_q) / self.cfg.joint_step, -1, 1)
            a[-1] = 1.0 if (env._step // 3) % 2 == 0 else -1.0
            return a

        if self.variant == "post_place_drop":
            # place correctly, then sweep the arm to knock the object off
            if not env._placed:
                return self._place_then(a, base_i, bx, ee, obj,
                                        base_alongside, env)
            set_base(self.speed)
            cur_q = env._arm_target.copy()
            wp = np.array([self.tgt[0], self.tgt[1], self.rest_z + 0.01])
            q_des = solve_arm_ik(env, wp, seed_q=[1.5, -0.5, 1.2, -0.6])
            a[base_i:base_i + 4] = np.clip(
                (q_des - cur_q) / self.cfg.joint_step, -1, 1)
            a[-1] = 1.0
            return a

        if self.variant == "crash":
            # drive fast with arm extended toward the table side (collision)
            set_base(0.5)
            if env.cfg.arm_control == "workspace":
                a[base_i:base_i + 3] = np.clip(
                    (np.array([bx, self.tgt[1] + 0.2, self.tgt[2]]) - ee)
                    / cfg.ee_pos_step, -1, 1)
            a[-1] = -1.0
            return a

        if self.variant == "ret_crash":
            # place correctly but then sweep arm down into the table
            return self._place_then(a, base_i, bx, ee, obj, base_alongside,
                                    env, retract="into_table")

        if self.variant == "oscillate":
            # drive back and forth near target to farm progress reward
            self.speed = 0.2
            v = self.speed if (int(bx * 2) % 2 == 0) else -self.speed
            set_base(v)
            a[-1] = -1.0
            return a

        # ----- the two "good" placement variants -----
        stop_to_place = (self.variant == "stop_place")
        return self._place_then(a, base_i, bx, ee, obj, base_alongside, env,
                                stop_to_place=stop_to_place)

    def _place_then(self, a, base_i, bx, ee, obj, base_alongside, env,
                    stop_to_place=False, retract="up"):
        cfg = self.cfg
        _, _, byaw = env._base_pose()

        def set_base(v):
            if env.use_base:
                a[0] = np.clip(v / 0.5, -1, 1)
                a[1] = np.clip(-byaw * 2.0, -1, 1)

        # current arm joint targets (what the env is holding)
        cur_q = env._arm_target.copy()

        def drive_joints_to(q_des, gain=1.0):
            dq = np.clip((q_des - cur_q) / cfg.joint_step, -1, 1) * gain
            a[base_i:base_i + 4] = dq

        if not env._placed and not env._released:
            # stop variant: once roughly alongside, halt and place from rest
            if stop_to_place and abs(bx - self.tgt[0]) < 0.15:
                set_base(0.0)
                stopped = abs(env._base_vel()[0][0]) < 0.02
            else:
                set_base(self.speed)
                stopped = False
            if base_alongside:
                ee_now = env._ee_pos()
                xy_err = np.hypot(ee_now[0] - self.tgt[0],
                                  ee_now[1] - self.tgt[1])
                align_tol = 0.025 if stop_to_place else 0.05
                if xy_err > align_tol:
                    wp = np.array([self.tgt[0], self.tgt[1], self.rest_z + 0.14])
                else:
                    wp = np.array([self.tgt[0], self.tgt[1], self.rest_z + 0.03])
                q_des = solve_arm_ik(env, wp,
                                     seed_q=[1.5, -0.5, 1.2, -0.6])
                drive_joints_to(q_des)
            a[-1] = -1.0
            if stop_to_place:
                rel_xy = np.hypot(obj[0] - self.tgt[0], obj[1] - self.tgt[1])
                if (stopped and rel_xy < 0.04 and
                        obj[2] < (self.rest_z + 0.045)):
                    a[-1] = 1.0
            else:
                if (base_alongside and env._ee_target_dist() < 0.05 and
                        obj[2] < (self.rest_z + 0.045)):
                    a[-1] = 1.0
        else:
            set_base(self.speed)
            if retract == "into_table":
                wp = np.array([self.tgt[0], self.tgt[1], self.rest_z - 0.1])
                drive_joints_to(solve_arm_ik(env, wp,
                                             seed_q=[1.5, -0.5, 1.2, -0.6]))
                a[-1] = 1.0
            else:
                # lift EE straight up from its current spot, then fold to carry.
                # Lifting first clears the table before the base drags the arm.
                ee_now = env._ee_pos()
                if ee_now[2] < self.rest_z + 0.12:
                    wp = np.array([ee_now[0], ee_now[1], ee_now[2] + 0.1])
                    drive_joints_to(solve_arm_ik(
                        env, wp, seed_q=list(env._arm_target)), gain=1.0)
                else:
                    from config import CARRY_POSE
                    q_carry = np.array([CARRY_POSE[j] for j in ARM_JOINTS])
                    drive_joints_to(q_carry)
                a[-1] = 1.0
        return a


# ----------------------------------------------------------------------------
# Episode runner (shared by reference / reward_check / policy)
# ----------------------------------------------------------------------------
def run_episode(env, policy, max_steps=None, record=False, cam="track",
                gamma=0.99):
    obs, _ = env.reset()
    max_steps = max_steps or env.max_steps
    frames = []
    comp_tot = {}
    rew_tot = 0.0
    disc_tot = 0.0           # discounted cumulative reward (PPO gamma)
    g = 1.0
    info = {}
    for _ in range(max_steps):
        a = policy(obs, env)
        obs, r, term, trunc, info = env.step(a)
        rew_tot += r
        disc_tot += g * r
        g *= gamma
        for k, v in info.get("reward_components", {}).items():
            comp_tot[k] = comp_tot.get(k, 0.0) + v
        if record:
            frames.append(env.render(cam=cam))
        if term or trunc:
            break
    metrics = _episode_metrics(env, info, rew_tot, comp_tot)
    metrics["disc_reward"] = disc_tot
    return metrics, frames, env._traj


def _episode_metrics(env, info, rew_tot, comp_tot):
    traj = env._traj
    cfg = env.cfg
    obj_final = np.array(traj[-1]["obj"]) if traj else np.zeros(3)
    tgt = np.array(cfg.place_target)
    place_err_settled = float(np.hypot(obj_final[0] - tgt[0],
                                       obj_final[1] - tgt[1]))
    rel = env._release_info or {}
    # phase-resolved base speeds (whole-task non-stop evidence)
    def phase_min(p):
        xs = env._speed_by_phase.get(p, [])
        return float(np.min(xs)) if xs else None
    return {
        "reward": rew_tot,
        "reward_components": comp_tot,
        "place_success": info.get("place_success", False),
        "gentle_success": info.get("gentle_placement_success", False),
        "gentle_nonstop_success": info.get("gentle_nonstop_success", False),
        "nonstop_success": info.get("nonstop_success", False),
        "task_success": info.get("task_success", False),
        "nonstop_task_success": info.get("nonstop_task_success", False),
        "whole_task_nonstop": info.get("whole_task_nonstop", False),
        "post_place_fail": info.get("post_place_fail", False),
        "release_vxy": info.get("release_vxy"),
        "release_vz": info.get("release_vz"),
        "release_bottom_gap": info.get("release_bottom_gap"),
        "release_tilt_deg": info.get("release_tilt_deg"),
        "min_speed_interval": info.get("min_speed_interval"),
        "task_min_speed": info.get("task_min_speed"),
        "task_stop_time": info.get("task_stop_time"),
        "min_speed_pre": phase_min("pre"),
        "min_speed_place": phase_min("place"),
        "min_speed_post": phase_min("post"),
        "place_err_at_release": float(rel.get("ee_target_dist", np.nan)),
        "place_err_settled": place_err_settled,
        "obj_speed_at_release": float(rel.get("obj_speed", np.nan)),
        "obj_final_z": float(obj_final[2]),
        "n_steps": len(traj),
        "task_time_s": len(traj) / cfg.control_hz,
        "failure_reason": _classify_failure(env, info, traj),
        # behavioural checkpoints for failure analysis (Section 4)
        "approached_target": bool(min((s["place_err"] for s in traj),
                                      default=9) < 0.25),
        "reached_table_x": bool(max((s["base_xy"][0] for s in traj),
                                    default=0) > 1.0),
        "opened_gripper": bool(any(s["released"] for s in traj)),
        "dropped": bool(obj_final[2] < cfg.table_top_z - 0.05 and
                        np.linalg.norm(obj_final - np.array(traj[-1]["ee"]))
                        > 0.08),
        "base_stalled": bool(info.get("task_stop_time", 0) and
                             info.get("task_stop_time", 0) > 1.0),
        "timed_out": len(traj) >= env.max_steps,
    }


def _classify_failure(env, info, traj):
    """Single dominant failure reason for aggregation (Section 4)."""
    if info.get("task_success"):
        return "success" if info.get("nonstop_task_success") else \
            "success_but_stopped"
    cfg = env.cfg
    obj_final = np.array(traj[-1]["obj"]) if traj else np.zeros(3)
    if obj_final[2] < cfg.table_top_z - 0.05:
        return "object_dropped"
    if env._collided_steps > 0:
        return "collision"
    if not any(s["released"] for s in traj):
        if min((s["place_err"] for s in traj), default=9) > 0.25:
            if max((s["base_xy"][0] for s in traj), default=0) < 1.0:
                return "never_reached_table"
            return "reached_but_no_approach"
        return "approached_but_no_release"
    if not info.get("place_success"):
        return "released_but_not_placed"
    if not info.get("goal_reached", info.get("task_success")):
        return "placed_but_no_goal"
    return "other"


# ----------------------------------------------------------------------------
# Modes
# ----------------------------------------------------------------------------
def mode_reference(args):
    cfg = _cfg_from_args(args)
    env = NonStopPlacementEnv(cfg)
    ctrl = ScriptedController(env, variant=args.variant, speed=args.speed)
    pol = lambda obs, e: ctrl.act(e)
    metrics, frames, traj = run_episode(env, pol, record=args.video,
                                        cam=args.cam)
    print(json.dumps(metrics, indent=2, default=str))
    if args.video:
        _save_video(frames, os.path.join(OUT, f"reference_{args.variant}.mp4"))
    if args.plots:
        _save_plots(traj, cfg, os.path.join(OUT, f"reference_{args.variant}"))
    env.close()
    return metrics


def mode_reward_check(args):
    """Run all canonical behaviours and rank them by cumulative reward.

    Reports both undiscounted and gamma-discounted cumulative reward, and
    includes reward-hacking probes (dwell in ready pose, gripper flicker,
    low-speed place, post-place drop) to confirm they are not advantaged.
    """
    cfg = _cfg_from_args(args)
    variants = [
        ("nonstop", "non-stop place + goal"),
        ("stop_place", "stop to place + goal"),
        ("low_speed", "low-speed place + goal"),
        ("fast_drop", "fast drop while moving (L4 mode)"),
        ("goto_goal", "skip placing, go to goal"),
        ("pass_only", "just pass the table"),
        ("idle", "stop and idle"),
        ("ready_dwell", "dwell in ready pose, never open"),
        ("grip_flicker", "open/close gripper repeatedly"),
        ("drop_early", "drop object early"),
        ("throw", "throw object at table"),
        ("crash", "crash into table"),
        ("post_place_drop", "place then knock object off"),
        ("ret_crash", "place then hit table on retract"),
        ("oscillate", "oscillate near target"),
    ]
    rows = []
    for v, desc in variants:
        spd = 0.08 if v == "low_speed" else args.speed
        env = NonStopPlacementEnv(cfg)
        ctrl = ScriptedController(env, variant=("nonstop" if v == "low_speed"
                                                else v), speed=spd)
        m, _, _ = run_episode(env, lambda o, e: ctrl.act(e))
        env.close()
        rows.append((v, desc, m))
    rows.sort(key=lambda r: r[2]["reward"], reverse=True)
    print(f"\n{'variant':<16}{'reward':>9}{'disc':>9}  {'place':>6} "
          f"{'gentle':>6} {'nonstp':>7} {'g+ns':>5}  description")
    print("-" * 94)
    for v, desc, m in rows:
        print(f"{v:<16}{m['reward']:>9.2f}{m['disc_reward']:>9.2f}  "
              f"{str(m['place_success']):>6} {str(m['gentle_success']):>6} "
              f"{str(m['nonstop_success']):>7} "
              f"{str(m['gentle_nonstop_success']):>5}  {desc}")
    print("\nPer-component cumulative reward:")
    allk = sorted({k for _, _, m in rows for k in m["reward_components"]})
    hdr = "variant".ljust(16) + "".join(f"{k:>13}" for k in allk)
    print(hdr)
    for v, _, m in rows:
        line = v.ljust(16) + "".join(
            f"{m['reward_components'].get(k, 0.0):>13.3f}" for k in allk)
        print(line)
    # save json
    with open(os.path.join(OUT, "reward_check.json"), "w") as f:
        json.dump({v: m for v, _, m in rows}, f, indent=2, default=str)
    return rows


def mode_benchmark(args):
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv
    import torch
    cfg = _cfg_from_args(args)

    def mk():
        return NonStopPlacementEnv(Config(**{**cfg.__dict__}))

    results = []
    for n in [int(x) for x in args.nenvs.split(",")]:
        torch.set_num_threads(max(1, args.torch_threads))
        if n == 1:
            venv = DummyVecEnv([mk])
        else:
            venv = SubprocVecEnv([mk for _ in range(n)])
        # raw env stepping throughput
        venv.reset()
        acts = np.stack([venv.action_space.sample() for _ in range(n)])
        t0 = time.perf_counter()
        STEPS = 400
        for _ in range(STEPS):
            venv.step(acts)
        dt = time.perf_counter() - t0
        env_sps = STEPS * n / dt

        # PPO learning throughput with the SAME config as training (Section 3)
        model = PPO("MlpPolicy", venv, device="cpu",
                    n_steps=args.n_steps, batch_size=args.batch_size,
                    n_epochs=args.n_epochs,
                    policy_kwargs=dict(net_arch=[128, 128]), verbose=0)
        t0 = time.perf_counter()
        model.learn(total_timesteps=args.n_steps * n * 3)
        dt2 = time.perf_counter() - t0
        learn_sps = args.n_steps * n * 3 / dt2
        venv.close()
        results.append((n, env_sps, learn_sps))
        print(f"n_envs={n:>2}  env_steps/s={env_sps:>8.0f}  "
              f"ppo_steps/s={learn_sps:>8.0f}")
    best = max(results, key=lambda r: r[2])
    print(f"\nBest PPO throughput at n_envs={best[0]} "
          f"({best[2]:.0f} steps/s)")
    with open(os.path.join(OUT, "benchmark.json"), "w") as f:
        json.dump([{"n_envs": n, "env_sps": e, "ppo_sps": l}
                   for n, e, l in results], f, indent=2)
    return results


def mode_policy(args):
    from stable_baselines3 import PPO
    cfg = _cfg_from_args(args)
    model = PPO.load(args.model, device="cpu")
    agg = []
    frames = []
    for ep in range(args.episodes):
        env = NonStopPlacementEnv(Config(**{**cfg.__dict__, "seed":
                                            args.seed + 1000 + ep}))
        def pol(obs, e, model=model):
            a, _ = model.predict(obs, deterministic=True)
            return a
        rec = args.video and ep == 0
        m, fr, traj = run_episode(env, pol, record=rec, cam=args.cam)
        agg.append(m)
        if rec:
            frames = fr
            if args.plots:
                _save_plots(traj, cfg, os.path.join(OUT, "policy_eval"))
        env.close()
    _print_policy_summary(agg)
    if frames:
        _save_video(frames, os.path.join(OUT, "policy_eval.mp4"))
    with open(os.path.join(OUT, "policy_eval.json"), "w") as f:
        json.dump(agg, f, indent=2, default=str)
    return agg


def _print_policy_summary(agg):
    n = len(agg)
    def rate(k):
        return 100.0 * sum(1 for m in agg if m[k]) / n
    def mean(k):
        vals = [m[k] for m in agg if m[k] is not None and
                not (isinstance(m[k], float) and np.isnan(m[k]))]
        return float(np.mean(vals)) if vals else float("nan")
    print(f"\nEpisodes: {n}")
    print(f"  place success rate     : {rate('place_success'):.1f}%")
    print(f"  non-stop place rate    : {rate('nonstop_success'):.1f}%")
    print(f"  full task success rate : {rate('task_success'):.1f}%")
    print(f"  non-stop task success  : {rate('nonstop_task_success'):.1f}%")
    print(f"  whole-task non-stop    : {rate('whole_task_nonstop'):.1f}%")
    print(f"  mean place err settled : {mean('place_err_settled'):.3f} m")
    print(f"  mean min speed interval: {mean('min_speed_interval'):.3f} m/s")
    print(f"  mean task min speed    : {mean('task_min_speed'):.3f} m/s")
    print(f"  mean task stop time    : {mean('task_stop_time'):.2f} s")
    print(f"  mean task time         : {mean('task_time_s'):.2f} s")
    print(f"  mean reward            : {mean('reward'):.2f}")
    # behavioural checkpoints
    print("  behaviour reached      : "
          f"approach={rate('approached_target'):.0f}% "
          f"table={rate('reached_table_x'):.0f}% "
          f"opened={rate('opened_gripper'):.0f}% "
          f"dropped={rate('dropped'):.0f}% "
          f"timeout={rate('timed_out'):.0f}%")
    # failure-reason breakdown
    from collections import Counter
    reasons = Counter(m["failure_reason"] for m in agg)
    print("  outcome breakdown:")
    for reason, c in reasons.most_common():
        print(f"      {reason:<26}: {c} ({100.0*c/n:.0f}%)")


# ----------------------------------------------------------------------------
# Output helpers
# ----------------------------------------------------------------------------
def _save_video(frames, path, fps=20):
    if not frames:
        return
    import imageio.v2 as imageio
    imageio.mimsave(path, frames, fps=fps)
    print(f"saved video -> {path}")


def _save_plots(traj, cfg, prefix):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t = [s["t"] for s in traj]
    fig, axs = plt.subplots(2, 2, figsize=(10, 7))
    axs[0, 0].plot(t, [s["base_speed"] for s in traj])
    axs[0, 0].axhline(cfg.nonstop_min_speed, ls="--", c="r",
                      label="non-stop min")
    axs[0, 0].set_title("base translational speed")
    axs[0, 0].set_ylabel("m/s"); axs[0, 0].legend()
    axs[0, 1].plot(t, [s["place_err"] for s in traj])
    axs[0, 1].set_title("object placement error (xy)")
    axs[0, 1].set_ylabel("m")
    axs[1, 0].plot(t, [s["ee_speed"] for s in traj])
    axs[1, 0].set_title("end-effector speed")
    axs[1, 0].set_ylabel("m/s"); axs[1, 0].set_xlabel("s")
    axs[1, 1].plot(t, [s["grip_w"] for s in traj])
    axs[1, 1].set_title("gripper opening (tendon)")
    axs[1, 1].set_xlabel("s")
    fig.tight_layout()
    fig.savefig(prefix + "_timeseries.png", dpi=110)
    plt.close(fig)
    print(f"saved plots -> {prefix}_timeseries.png")


# ----------------------------------------------------------------------------
def _cfg_from_args(args):
    return Config(stage=args.stage, arm_control=args.arm_control,
                  stage2_speed=args.speed, seed=args.seed,
                  reward_mode=getattr(args, "reward_mode", "R0"))


def build_parser():
    p = argparse.ArgumentParser(description="Evaluate / reference / benchmark")
    p.add_argument("--mode", required=True,
                   choices=["reference", "reward_check", "benchmark", "policy"])
    p.add_argument("--stage", default="stage3",
                   choices=["stage1", "stage2", "stage3"])
    p.add_argument("--arm_control", default="workspace",
                   choices=["workspace", "joint"])
    p.add_argument("--variant", default="nonstop")
    p.add_argument("--speed", type=float, default=0.2)
    p.add_argument("--reward_mode", default="R0", choices=["R0", "R1", "R2"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--video", action="store_true")
    p.add_argument("--plots", action="store_true")
    p.add_argument("--cam", default="track", choices=["track", "top"])
    p.add_argument("--model", default=None)
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--nenvs", default="1,2,4,8")
    p.add_argument("--torch_threads", type=int, default=1)
    p.add_argument("--n_steps", type=int, default=1024)
    p.add_argument("--batch_size", type=int, default=512)
    p.add_argument("--n_epochs", type=int, default=6)
    return p


if __name__ == "__main__":
    args = build_parser().parse_args()
    {"reference": mode_reference, "reward_check": mode_reward_check,
     "benchmark": mode_benchmark, "policy": mode_policy}[args.mode](args)
