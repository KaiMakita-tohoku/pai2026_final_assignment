"""PPO training for the non-stop placement task (CPU only).

One training script for all stages; the stage and all experiment conditions
come from config.py / CLI args so no per-experiment file is duplicated.

CPU is forced explicitly, PyTorch threads are capped, rendering is disabled
during training (no renderer is created unless evaluate.py asks for one).
"""
import os
import argparse
import json
import numpy as np
import torch

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor

from config import Config
from env import NonStopPlacementEnv

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "outputs")
os.makedirs(OUT, exist_ok=True)


class SuccessLogger(BaseCallback):
    """Record rolling success rates and episode rewards to a .npz for plots.

    Reads the per-episode info dict that the env emits at termination, so no
    extra high-frequency logging happens inside the physics loop.
    """

    def __init__(self, window=50):
        super().__init__()
        self.window = window
        self.ep_rewards = []
        self.place = []
        self.nonstop = []
        self.gentle = []
        self.gentle_nonstop = []
        self.task = []
        self.timesteps = []

    def _on_step(self):
        for info in self.locals.get("infos", []):
            if "episode" in info:
                self.ep_rewards.append(info["episode"]["r"])
                self.place.append(float(info.get("place_success", False)))
                self.nonstop.append(float(info.get("nonstop_success", False)))
                self.gentle.append(
                    float(info.get("gentle_placement_success", False)))
                self.gentle_nonstop.append(
                    float(info.get("gentle_nonstop_success", False)))
                self.task.append(float(info.get("task_success", False)))
                self.timesteps.append(self.num_timesteps)
        return True

    def save(self, path):
        np.savez(path,
                 timesteps=np.array(self.timesteps),
                 ep_rewards=np.array(self.ep_rewards),
                 place=np.array(self.place),
                 nonstop=np.array(self.nonstop),
                 gentle=np.array(self.gentle),
                 gentle_nonstop=np.array(self.gentle_nonstop),
                 task=np.array(self.task))


def build_cfg(args, overrides=None):
    """Single source of truth for Config construction (used by BOTH train() and
    train_curriculum()). Applies CLI reward/start overrides, then per-Level
    overrides. Returns a Config so the exact same settings are used everywhere.
    """
    cfg = Config(stage=args.stage, arm_control=args.arm_control,
                 stage2_speed=args.speed, seed=args.seed,
                 reward_mode=args.reward_mode)
    # CLI overrides (apply only when set; <0 / 0 means "keep config default")
    if getattr(args, "curr_start_reach", -1.0) >= 0:
        cfg.curr_start_reach = args.curr_start_reach
    if getattr(args, "curr_jitter_reach", 0.0) > 0:
        cfg.curr_jitter_reach = args.curr_jitter_reach
    if getattr(args, "curr_base_x", -1.0) >= 0:
        cfg.curr_base_x = args.curr_base_x
    if getattr(args, "curr_jitter_base_x", 0.0) > 0:
        cfg.curr_jitter_base_x = args.curr_jitter_base_x
    if getattr(args, "w_vel", -1.0) >= 0:
        cfg.w_vel = args.w_vel
    if getattr(args, "vel_tol", -1.0) >= 0:
        cfg.vel_tol = args.vel_tol
    if getattr(args, "rsi_prob", -1.0) >= 0:
        cfg.rsi_prob = args.rsi_prob
    if getattr(args, "obs_object_up", False):
        cfg.obs_object_up = True
    # per-Level overrides (curriculum)
    for k, v in (overrides or {}).items():
        if k != "name":
            setattr(cfg, k, v)
    return cfg


def make_env_fn(cfg_dict, seed):
    def _f():
        cfg = Config(**cfg_dict)
        cfg.seed = seed
        env = NonStopPlacementEnv(cfg)
        return Monitor(env)
    return _f


# ----------------------------------------------------------------------------
# Curriculum level tables (data, not code duplication). Each Level is a dict of
# Config overrides. One env/one training script serves every Level.
#   stage1: anneal the arm start from near-placement to the full carry pose.
#   stage2: anneal base start x, arm start reach, and constant speed together,
#           changing primarily one knob per step so causes stay separable.
# The final Level of each is the real target condition.
# ----------------------------------------------------------------------------
CURRICULA = {
    "stage1": [
        dict(name="L1", curr_start_reach=0.95),
        dict(name="L2", curr_start_reach=0.88),
        dict(name="L3", curr_start_reach=0.80),
        dict(name="L4", curr_start_reach=0.70),
        dict(name="L5", curr_start_reach=0.58),
        dict(name="L6", curr_start_reach=0.45),
        dict(name="L7", curr_start_reach=0.30),
        dict(name="L8", curr_start_reach=0.15),
        dict(name="L9", curr_start_reach=0.00),
    ],
    # stage2: GENTLE non-stop placement while the base auto-drives at a constant
    # speed. Arm starts near the placement-ready pose (fixed near start, a valid
    # Stage-2 simplification); we anneal ONLY the speed. Scripted-reference
    # feasibility (new judging) shows gentle_nonstop is achievable from 0.10 m/s
    # up (interval speed >= 0.08); below that it is gentle but not non-stop. The
    # final level is the target condition 0.20 m/s. Promote on gentle_nonstop.
    "stage2": [
        dict(name="L1", curr_base_x=1.05, curr_start_reach=0.85, stage2_speed=0.10),
        dict(name="L2", curr_base_x=1.05, curr_start_reach=0.85, stage2_speed=0.125),
        dict(name="L3", curr_base_x=1.05, curr_start_reach=0.85, stage2_speed=0.15),
        dict(name="L4", curr_base_x=1.05, curr_start_reach=0.85, stage2_speed=0.175),
        dict(name="L5", curr_base_x=1.05, curr_start_reach=0.85, stage2_speed=0.20),
    ],
    "stage3": [
        dict(name="L1", curr_base_x=0.90, curr_start_reach=0.80),
        dict(name="L2", curr_base_x=0.50, curr_start_reach=0.50),
        dict(name="L3", curr_base_x=0.20, curr_start_reach=0.20),
        dict(name="L4", curr_base_x=0.00, curr_start_reach=0.00),
    ],
}


def evaluate_model(model, cfg, n_episodes=20, seed_base=10000, jitter=False):
    """In-loop evaluation over independent seeds. Accepts a Config (or dict).

    Returns success rates (place / gentle / nonstop / gentle_nonstop) and mean
    release-quality diagnostics (vxy, vz, slide). When jitter is True a small
    physically-safe start variation is applied so the score reflects robustness.
    """
    base = cfg.__dict__.copy() if isinstance(cfg, Config) else dict(cfg)
    place = nonstop = gentle = gentle_nonstop = 0
    errs = []
    vxy = []
    vz = []
    slides = []
    for ep in range(n_episodes):
        cd = dict(base)
        cd["seed"] = seed_base + ep
        if jitter:
            cd["curr_jitter_base_x"] = max(cd.get("curr_jitter_base_x", 0.0),
                                           0.05)
            cd["curr_jitter_reach"] = max(cd.get("curr_jitter_reach", 0.0),
                                          0.05)
        env = NonStopPlacementEnv(Config(**cd))
        obs, _ = env.reset(seed=cd["seed"])
        info = {}
        for _ in range(env.max_steps):
            a, _ = model.predict(obs, deterministic=True)
            obs, r, term, trunc, info = env.step(a)
            if term or trunc:
                break
        place += int(info.get("place_success", False))
        nonstop += int(info.get("nonstop_success", False))
        gentle += int(info.get("gentle_placement_success", False))
        gentle_nonstop += int(info.get("gentle_nonstop_success", False))
        o = env._obj_pos()
        t = env._target()
        errs.append(float(np.hypot(o[0] - t[0], o[1] - t[1])))
        if info.get("release_vxy") is not None:
            vxy.append(info["release_vxy"])
            vz.append(info["release_vz"])
        if info.get("net_slide") is not None:
            slides.append(info["net_slide"])
        env.close()

    def mean(xs):
        return float(np.mean(xs)) if xs else float("nan")
    return dict(place_rate=place / n_episodes,
                nonstop_rate=nonstop / n_episodes,
                gentle_rate=gentle / n_episodes,
                gentle_nonstop_rate=gentle_nonstop / n_episodes,
                mean_err=float(np.mean(errs)),
                mean_release_vxy=mean(vxy),
                mean_release_vz=mean(vz),
                mean_slide=mean(slides))


def _make_model(venv, args):
    if getattr(args, "init_model", None):
        model = PPO.load(args.init_model, env=venv, device="cpu")
        model.ent_coef = args.ent_coef
        return model
    return PPO(
        "MlpPolicy", venv, device="cpu", seed=args.seed,
        n_steps=args.n_steps, batch_size=args.batch_size,
        n_epochs=args.n_epochs,
        gamma=0.99, gae_lambda=0.95, clip_range=0.2, ent_coef=args.ent_coef,
        learning_rate=3e-4, policy_kwargs=dict(net_arch=[128, 128]),
        verbose=0,
    )


def _learn_chunk(model, cb, target_transitions, started):
    """Train for ~target_transitions real transitions; return the actual count.

    reset_num_timesteps is True only on the very first chunk of a run so SB3's
    schedules start cleanly; for a warm-started model that also zeroes
    num_timesteps, so we measure the delta AFTER the (possible) reset to avoid a
    negative count."""
    reset = not started
    if reset:
        # do a tiny no-op learn is unnecessary; instead reset then measure
        model.learn(total_timesteps=target_transitions, callback=cb,
                    reset_num_timesteps=True, progress_bar=False)
        return int(model.num_timesteps)
    before = model.num_timesteps
    model.learn(total_timesteps=target_transitions, callback=cb,
                reset_num_timesteps=False, progress_bar=False)
    return int(model.num_timesteps - before)


def train(args):
    """Single-condition training (no curriculum)."""
    torch.set_num_threads(max(1, args.torch_threads))
    cfg = build_cfg(args)
    cfg_dict = cfg.__dict__.copy()

    fns = [make_env_fn(cfg_dict, args.seed + i) for i in range(args.nenvs)]
    venv = DummyVecEnv(fns) if args.nenvs == 1 else SubprocVecEnv(fns)
    model = _make_model(venv, args)
    cb = SuccessLogger()

    exp = f"_{args.exp_id}" if args.exp_id else ""
    tag = f"{args.stage}_{args.arm_control}_{args.reward_mode}{exp}_s{args.seed}"
    model_path = os.path.join(OUT, f"ppo_{tag}.zip")
    best_path = os.path.join(OUT, f"ppo_{tag}_best.zip")
    metric = args.promote_metric
    # best-model key: primary = promotion metric; secondary = release quality
    # (lower vxy+vz+slide is better). The secondary only breaks ties / lets a
    # run with 0% on the primary still keep its *least-bad* checkpoint -- it is
    # NOT treated as a success.
    best_key = (-1.0, -1.0)
    consec = 0
    used = 0                       # REAL transitions (num_timesteps delta)
    started = False
    history = []
    # record the exact resolved config + PPO hyperparameters for reproducible
    # evaluation (Section 3.1).
    run_meta = dict(config=cfg.__dict__.copy(),
                    ppo=dict(n_steps=args.n_steps, batch_size=args.batch_size,
                             n_epochs=args.n_epochs, ent_coef=args.ent_coef,
                             gamma=0.99, net_arch=[128, 128],
                             nenvs=args.nenvs, seed=args.seed,
                             init_model=args.init_model),
                    promote_metric=metric, promote_thresh=args.promote_thresh)
    print(f"[train {tag}] reward_mode={cfg.reward_mode} "
          f"w_vel={cfg.w_vel} vel_tol={cfg.vel_tol} "
          f"curr_base_x={cfg.curr_base_x} curr_start_reach={cfg.curr_start_reach} "
          f"speed={cfg.stage2_speed} metric={metric}")
    rollout = args.n_steps * args.nenvs
    while used + rollout <= args.timesteps:   # strict: full rollout must fit
        used += _learn_chunk(model, cb, args.level_chunk, started)
        started = True
        ev = evaluate_model(model, cfg, n_episodes=args.eval_eps,
                            seed_base=20000 + used)
        history.append(dict(real_steps=used, **ev))
        print(f"  real_steps={used:>7} place={ev['place_rate']*100:5.1f}% "
              f"gentle={ev['gentle_rate']*100:5.1f}% "
              f"nonstop={ev['nonstop_rate']*100:5.1f}% "
              f"g_nonstop={ev['gentle_nonstop_rate']*100:5.1f}% "
              f"vxy={ev['mean_release_vxy']:.3f} vz={ev['mean_release_vz']:.3f} "
              f"slide={ev['mean_slide']:.3f} err={ev['mean_err']:.3f}")
        # secondary quality score (used only to break metric ties / keep the
        # least-bad checkpoint when the metric stays 0). Prefer models that
        # actually PLACE, then low release velocity + slide. A NaN (no release)
        # is treated as worst, so a non-releasing checkpoint never wins over a
        # releasing one.
        q = (ev["place_rate"]
             - _nan0(ev['mean_release_vxy'], 9) - _nan0(ev['mean_release_vz'], 9)
             - _nan0(ev['mean_slide'], 9))
        key = (ev[metric], q)
        if key > best_key:
            best_key = key
            model.save(best_path)
        if ev[metric] >= args.promote_thresh:
            consec += 1
            if consec >= 2:
                print(f"  reached {metric} >= {args.promote_thresh} twice.")
                break
        else:
            consec = 0
    # keep the best-by-(metric,quality) model. If the primary metric never rose
    # above 0, we still keep the best-quality checkpoint, but mark it clearly.
    import shutil
    if os.path.exists(best_path):
        shutil.copyfile(best_path, model_path)
        os.remove(best_path)
        kind = "success" if best_key[0] > 0 else "best-quality(no success)"
        print(f"using {kind} model ({metric}={best_key[0]:.2f})")
    else:
        model.save(model_path)
    cb.save(os.path.join(OUT, f"train_log_{tag}.npz"))
    run_meta["history"] = history
    run_meta["real_timesteps"] = used
    with open(os.path.join(OUT, f"run_{tag}.json"), "w") as f:
        json.dump(run_meta, f, indent=2, default=str)
    venv.close()
    print(f"saved model -> {model_path}  (real timesteps={used})")
    if args.plots:
        _plot_training(os.path.join(OUT, f"train_log_{tag}.npz"),
                       os.path.join(OUT, f"train_curve_{tag}.png"))
    return model_path


def _nan0(x, default=0.0):
    return default if (x is None or (isinstance(x, float) and np.isnan(x))) else x


def train_curriculum(args):
    """Run a stage's curriculum on ONE continuously-updated policy. Promote a
    Level only after the chosen metric (args.promote_metric) reaches the
    threshold on two consecutive independent evals. Weights are reused only
    WITHIN the stage (never across stages). Honours a global real-transition
    budget (args.timesteps) in addition to the per-Level budget."""
    torch.set_num_threads(max(1, args.torch_threads))
    levels = CURRICULA[args.stage]
    exp = f"_{args.exp_id}" if args.exp_id else ""
    tag = f"{args.stage}_{args.arm_control}_{args.reward_mode}{exp}_s{args.seed}"
    metric = args.promote_metric
    history = []
    agg_log = SuccessLogger()
    model = None
    venv = None
    best_key = (-1, -1.0)          # (level_index, metric): deepest, then rate
    best_path = os.path.join(OUT, f"ppo_{tag}_best.zip")
    total_used = 0                 # REAL transitions across the whole curriculum
    started = False

    for li, lvl in enumerate(levels):
        if total_used >= args.timesteps:
            print(f"global budget {args.timesteps} reached; stopping before "
                  f"{lvl['name']}.")
            break
        cfg = build_cfg(args, overrides=lvl)
        eval_cfg = Config(**cfg.__dict__.copy())   # clean (no train jitter)
        if args.train_jitter_reach > 0 and "curr_start_reach" in lvl:
            cfg.curr_jitter_reach = args.train_jitter_reach
        if args.train_jitter_base_x > 0 and "curr_base_x" in lvl:
            cfg.curr_jitter_base_x = args.train_jitter_base_x
        cfg_dict = cfg.__dict__.copy()
        fns = [make_env_fn(cfg_dict, args.seed + 100 * li + i)
               for i in range(args.nenvs)]
        new_venv = (DummyVecEnv(fns) if args.nenvs == 1
                    else SubprocVecEnv(fns))
        if model is None:
            venv = new_venv
            model = _make_model(venv, args)
        else:
            if venv is not None:
                venv.close()
            venv = new_venv
            model.set_env(venv)

        print(f"\n=== {args.stage} {lvl['name']} "
              f"{ {k: v for k, v in lvl.items() if k != 'name'} } "
              f"reward_mode={cfg.reward_mode} w_vel={cfg.w_vel} "
              f"vel_tol={cfg.vel_tol} metric={metric} ===")
        consec = 0
        used = 0                   # REAL transitions in this level
        promoted = False
        rollout = args.n_steps * args.nenvs   # one full PPO rollout
        # strict budget: only start a chunk if a full rollout still fits in the
        # per-level AND global budgets, so neither cap is exceeded.
        while (used + rollout <= args.level_budget and
               total_used + rollout <= args.timesteps):
            req = min(args.level_chunk, args.timesteps - total_used)
            d = _learn_chunk(model, agg_log, req, started)
            started = True
            used += d
            total_used += d
            ev = evaluate_model(model, eval_cfg, n_episodes=args.eval_eps,
                                seed_base=20000 + total_used,
                                jitter=args.eval_jitter)
            history.append(dict(level=lvl["name"], steps_in_level=used,
                                total_steps=total_used, **ev))
            print(f"  {lvl['name']} used={used:>7} total={total_used:>7} "
                  f"place={ev['place_rate']*100:5.1f}% "
                  f"gentle={ev['gentle_rate']*100:5.1f}% "
                  f"nonstop={ev['nonstop_rate']*100:5.1f}% "
                  f"g_nonstop={ev['gentle_nonstop_rate']*100:5.1f}% "
                  f"{metric}={ev[metric]*100:5.1f}% err={ev['mean_err']:.3f}")
            # best model: deepest level reached with the highest metric value
            key = (li, ev[metric])
            if key > best_key and ev[metric] > 0:
                best_key = key
                model.save(best_path)
            if ev[metric] >= args.promote_thresh:
                consec += 1
                if consec >= 2:
                    promoted = True
                    break
            else:
                consec = 0
        status = "PROMOTED" if promoted else "NOT-PROMOTED"
        print(f"  -> {lvl['name']} {status} after {used} real steps "
              f"(total {total_used})")
        # Promotion gates the curriculum by DEFAULT: an unsolved level stops the
        # run unless --allow_skip is given (a clearly-labelled non-curriculum
        # experiment). This prevents advancing speeds at 0% gentle_nonstop.
        if not promoted and not args.allow_skip:
            print(f"  STOP: {lvl['name']} not solved on {metric}; not "
                  f"advancing (use --allow_skip to override).")
            break

    model_path = os.path.join(OUT, f"ppo_{tag}.zip")
    import shutil
    if best_key[1] > 0 and os.path.exists(best_path):
        shutil.copyfile(best_path, model_path)
        print(f"using best model: level_index={best_key[0]} "
              f"{metric}={best_key[1]:.2f}")
        os.remove(best_path)
    else:
        model.save(model_path)
    agg_log.save(os.path.join(OUT, f"train_log_{tag}.npz"))
    with open(os.path.join(OUT, f"curriculum_{tag}.json"), "w") as f:
        json.dump(dict(metric=metric, promote_thresh=args.promote_thresh,
                       real_timesteps=total_used, history=history),
                  f, indent=2, default=str)
    if venv is not None:
        venv.close()
    print(f"\nsaved model -> {model_path}  (real timesteps={total_used})")
    if args.plots:
        _plot_training(os.path.join(OUT, f"train_log_{tag}.npz"),
                       os.path.join(OUT, f"train_curve_{tag}.png"))
        _plot_curriculum(history,
                         os.path.join(OUT, f"curriculum_curve_{tag}.png"), metric)
    return model_path


def _plot_training(npz_path, out_png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d = np.load(npz_path)
    if len(d["timesteps"]) == 0:
        print("no completed episodes to plot")
        return
    t = d["timesteps"]

    def roll(x, w=20):
        if len(x) < 1:
            return x
        w = min(w, len(x))
        return np.convolve(x, np.ones(w) / w, mode="valid")
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    axs[0].plot(t[-len(roll(d["ep_rewards"])):], roll(d["ep_rewards"]))
    axs[0].set_title("episode reward (rolling)")
    axs[0].set_xlabel("timesteps")
    for k, lbl in [("place", "place"), ("gentle", "gentle"),
                   ("nonstop", "non-stop"), ("gentle_nonstop", "gentle+ns"),
                   ("task", "task")]:
        if k not in d:
            continue
        r = roll(d[k])
        axs[1].plot(t[-len(r):], r, label=lbl)
    axs[1].set_title("success rate (rolling)")
    axs[1].set_xlabel("timesteps")
    axs[1].set_ylim(-0.05, 1.05)
    axs[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out_png, dpi=110)
    plt.close(fig)
    print(f"saved training curve -> {out_png}")


def _plot_curriculum(history, out_png, metric="place_rate"):
    if not history:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ts = [h["total_steps"] for h in history]
    fig, ax = plt.subplots(figsize=(8, 4))
    for k in ["place_rate", "gentle_rate", "nonstop_rate",
              "gentle_nonstop_rate"]:
        ax.plot(ts, [h.get(k, 0) for h in history], "-o", ms=3, label=k)
    seen = set()
    for h in history:
        if h["level"] not in seen:
            seen.add(h["level"])
            ax.axvline(h["total_steps"], ls=":", c="gray", alpha=0.5)
            ax.text(h["total_steps"], 1.02, h["level"], fontsize=8)
    ax.set_xlabel("real timesteps")
    ax.set_ylabel("eval success rate")
    ax.set_ylim(-0.05, 1.1)
    ax.legend(fontsize=7)
    ax.set_title(f"curriculum progression (promote on {metric})")
    fig.tight_layout()
    fig.savefig(out_png, dpi=110)
    plt.close(fig)
    print(f"saved curriculum curve -> {out_png}")


def build_parser():
    p = argparse.ArgumentParser(description="PPO training (CPU)")
    p.add_argument("--stage", default="stage1",
                   choices=["stage1", "stage2", "stage3"])
    p.add_argument("--arm_control", default="joint",
                   choices=["workspace", "joint"])
    p.add_argument("--speed", type=float, default=0.2,
                   help="constant base speed for stage2 (single-run only)")
    p.add_argument("--timesteps", type=int, default=300000,
                   help="budget for a single-condition run")
    p.add_argument("--nenvs", type=int, default=8)
    p.add_argument("--n_steps", type=int, default=1024)
    p.add_argument("--batch_size", type=int, default=512)
    p.add_argument("--n_epochs", type=int, default=6)
    p.add_argument("--torch_threads", type=int, default=1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--ent_coef", type=float, default=0.02)
    p.add_argument("--plots", action="store_true")
    p.add_argument("--reward_mode", default="R0", choices=["R0", "R1", "R2", "R3"])
    p.add_argument("--init_model", default=None,
                   help="warm-start weights (within-stage reuse only)")
    p.add_argument("--exp_id", default="",
                   help="experiment identifier appended to output filenames so "
                        "runs with different settings do not overwrite")
    p.add_argument("--promote_metric", default="place_rate",
                   help="eval metric for promotion/best (e.g. "
                        "gentle_nonstop_rate)")
    p.add_argument("--w_vel", type=float, default=-1.0,
                   help="override R2 velocity-penalty weight (<0 = keep config)")
    p.add_argument("--vel_tol", type=float, default=-1.0,
                   help="override R2 velocity tolerance (<0 = keep config)")
    p.add_argument("--rsi_prob", type=float, default=-1.0,
                   help="RSI reset probability (<0 = keep config default 0)")
    p.add_argument("--obs_object_up", action="store_true",
                   help="R3-O: add the object world up-vector (ORACLE) to the "
                        "observation so the policy can perceive tilt")
    # single-run start overrides (for experiments; no new files)
    p.add_argument("--curr_start_reach", type=float, default=-1.0)
    p.add_argument("--curr_jitter_reach", type=float, default=0.0)
    p.add_argument("--curr_base_x", type=float, default=-1.0)
    p.add_argument("--curr_jitter_base_x", type=float, default=0.0)
    # curriculum controls
    p.add_argument("--curriculum", action="store_true",
                   help="run the stage's curriculum with auto promotion")
    p.add_argument("--level_budget", type=int, default=250000,
                   help="max steps per Level before giving up on promotion")
    p.add_argument("--level_chunk", type=int, default=25000,
                   help="steps between in-loop evaluations")
    p.add_argument("--eval_eps", type=int, default=20)
    p.add_argument("--promote_thresh", type=float, default=0.8)
    p.add_argument("--eval_jitter", action="store_true",
                   help="apply small start jitter during in-loop eval")
    p.add_argument("--train_jitter_reach", type=float, default=0.0,
                   help="jitter band on start_reach during curriculum training")
    p.add_argument("--train_jitter_base_x", type=float, default=0.0,
                   help="jitter band on base_x during curriculum training")
    p.add_argument("--allow_skip", action="store_true",
                   help="advance the curriculum even if a Level is NOT promoted "
                        "(labels a non-curriculum experiment; default stops)")
    return p


if __name__ == "__main__":
    args = build_parser().parse_args()
    if args.curriculum:
        train_curriculum(args)
    else:
        train(args)
