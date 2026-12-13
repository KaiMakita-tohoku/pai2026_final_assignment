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
        self.task = []
        self.timesteps = []

    def _on_step(self):
        for info in self.locals.get("infos", []):
            if "episode" in info:
                self.ep_rewards.append(info["episode"]["r"])
                self.place.append(float(info.get("place_success", False)))
                self.nonstop.append(float(info.get("nonstop_success", False)))
                self.task.append(float(info.get("task_success", False)))
                self.timesteps.append(self.num_timesteps)
        return True

    def save(self, path):
        np.savez(path,
                 timesteps=np.array(self.timesteps),
                 ep_rewards=np.array(self.ep_rewards),
                 place=np.array(self.place),
                 nonstop=np.array(self.nonstop),
                 task=np.array(self.task))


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
    # stage2: the base auto-drives at a constant speed; learn arm+gripper to
    # place while passing. Stage 2 isolates placement-WHILE-MOVING, so the arm
    # may start near the placement-ready pose (a valid Stage-2 simplification);
    # we primarily anneal ONE moving-difficulty knob per step -- first the
    # SPEED, then the base START (how far the base travels / how briefly it is
    # alongside the target). The final level is the target condition: origin
    # start, 0.20 m/s. (reach kept moderate so the skill under test is the
    # moving descent+release, not a long static reach.)
    "stage2": [
        dict(name="L1", curr_base_x=1.05, curr_start_reach=0.85, stage2_speed=0.05),
        dict(name="L2", curr_base_x=1.05, curr_start_reach=0.85, stage2_speed=0.10),
        dict(name="L3", curr_base_x=1.05, curr_start_reach=0.85, stage2_speed=0.15),
        dict(name="L4", curr_base_x=1.05, curr_start_reach=0.85, stage2_speed=0.20),
        dict(name="L5", curr_base_x=0.80, curr_start_reach=0.70, stage2_speed=0.20),
        dict(name="L6", curr_base_x=0.55, curr_start_reach=0.55, stage2_speed=0.20),
        dict(name="L7", curr_base_x=0.30, curr_start_reach=0.35, stage2_speed=0.20),
        dict(name="L8", curr_base_x=0.10, curr_start_reach=0.15, stage2_speed=0.20),
        dict(name="L9", curr_base_x=0.00, curr_start_reach=0.00, stage2_speed=0.20),
    ],
    "stage3": [
        dict(name="L1", curr_base_x=0.90, curr_start_reach=0.80),
        dict(name="L2", curr_base_x=0.50, curr_start_reach=0.50),
        dict(name="L3", curr_base_x=0.20, curr_start_reach=0.20),
        dict(name="L4", curr_base_x=0.00, curr_start_reach=0.00),
    ],
}


def evaluate_model(model, cfg_dict, n_episodes=20, seed_base=10000,
                   jitter=False):
    """Quick in-loop evaluation: place-success rate over independent seeds.

    When jitter is True a small physically-safe start variation is applied so
    the score reflects robustness, not just the single fixed start.
    """
    place = nonstop = gentle = gentle_nonstop = 0
    errs = []
    for ep in range(n_episodes):
        cd = dict(cfg_dict)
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
        env.close()
    return dict(place_rate=place / n_episodes,
                nonstop_rate=nonstop / n_episodes,
                gentle_rate=gentle / n_episodes,
                gentle_nonstop_rate=gentle_nonstop / n_episodes,
                mean_err=float(np.mean(errs)))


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


def train(args):
    """Single-condition training (no curriculum)."""
    torch.set_num_threads(max(1, args.torch_threads))
    cfg = Config(stage=args.stage, arm_control=args.arm_control,
                 stage2_speed=args.speed, seed=args.seed,
                 reward_mode=args.reward_mode)
    if args.curr_start_reach >= 0:
        cfg.curr_start_reach = args.curr_start_reach
    if args.curr_jitter_reach > 0:
        cfg.curr_jitter_reach = args.curr_jitter_reach
    if args.curr_base_x >= 0:
        cfg.curr_base_x = args.curr_base_x
    if args.curr_jitter_base_x > 0:
        cfg.curr_jitter_base_x = args.curr_jitter_base_x
    if args.w_vel >= 0:
        cfg.w_vel = args.w_vel
    if args.vel_tol >= 0:
        cfg.vel_tol = args.vel_tol
    cfg_dict = cfg.__dict__.copy()

    fns = [make_env_fn(cfg_dict, args.seed + i) for i in range(args.nenvs)]
    venv = DummyVecEnv(fns) if args.nenvs == 1 else SubprocVecEnv(fns)
    model = _make_model(venv, args)
    cb = SuccessLogger()

    tag = f"{args.stage}_{args.arm_control}_{args.reward_mode}_s{args.seed}"
    model_path = os.path.join(OUT, f"ppo_{tag}.zip")
    best_path = os.path.join(OUT, f"ppo_{tag}_best.zip")
    # chunked training with periodic gentle-nonstop evaluation; keep the best
    # model by gentle_nonstop rate and early-stop on two consecutive >= thresh.
    chunk = args.level_chunk
    used = 0
    consec = 0
    best_key = (-1.0, -1.0)
    history = []
    metric = args.promote_metric      # e.g. "gentle_nonstop_rate"
    while used < args.timesteps:
        model.learn(total_timesteps=chunk, callback=cb,
                    reset_num_timesteps=(used == 0), progress_bar=False)
        used += chunk
        ev = evaluate_model(model, cfg_dict, n_episodes=args.eval_eps,
                            seed_base=20000 + used)
        history.append(dict(steps=used, **ev))
        print(f"  steps={used:>7} place={ev['place_rate']*100:5.1f}% "
              f"gentle={ev['gentle_rate']*100:5.1f}% "
              f"nonstop={ev['nonstop_rate']*100:5.1f}% "
              f"gentle_nonstop={ev['gentle_nonstop_rate']*100:5.1f}% "
              f"err={ev['mean_err']:.3f}")
        key = (ev[metric], ev["gentle_rate"])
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
    # keep the best-by-metric model
    if best_key[0] > 0 and os.path.exists(best_path):
        import shutil
        shutil.copyfile(best_path, model_path)
        os.remove(best_path)
        print(f"using best model ({metric}={best_key[0]:.2f})")
    else:
        model.save(model_path)
    cb.save(os.path.join(OUT, f"train_log_{tag}.npz"))
    with open(os.path.join(OUT, f"history_{tag}.json"), "w") as f:
        json.dump(history, f, indent=2)
    venv.close()
    print(f"saved model -> {model_path}")
    if args.plots:
        _plot_training(os.path.join(OUT, f"train_log_{tag}.npz"),
                       os.path.join(OUT, f"train_curve_{tag}.png"))
    return model_path


def train_curriculum(args):
    """Run a stage's curriculum: train each Level in turn on ONE continuously
    updated policy, promoting to the next Level only after the place-success
    rate reaches the promotion threshold on two consecutive independent evals.
    Weights are reused only WITHIN the stage (never across stages)."""
    torch.set_num_threads(max(1, args.torch_threads))
    levels = CURRICULA[args.stage]
    tag = f"{args.stage}_{args.arm_control}_s{args.seed}"
    history = []          # per-eval records for the curriculum log
    agg_log = SuccessLogger()  # accumulates episodes across all levels
    model = None
    venv = None

    base_cfg = Config(stage=args.stage, arm_control=args.arm_control,
                      seed=args.seed).__dict__.copy()
    best_key = (-1, -1.0)            # (level_index, place_rate): deepest then
    best_final_path = os.path.join(OUT, f"ppo_{tag}_best.zip")
    final_level_name = levels[-1]["name"]

    for li, lvl in enumerate(levels):
        cfg_dict = dict(base_cfg)
        for k, v in lvl.items():
            if k != "name":
                cfg_dict[k] = v
        # evaluation uses the exact level config (clean); training may add a
        # small jitter band so the policy generalises around each setting and
        # transfers to the next level instead of overfitting one start.
        eval_cfg = dict(cfg_dict)
        if args.train_jitter_reach > 0 and "curr_start_reach" in lvl:
            cfg_dict["curr_jitter_reach"] = args.train_jitter_reach
        if args.train_jitter_base_x > 0 and "curr_base_x" in lvl:
            cfg_dict["curr_jitter_base_x"] = args.train_jitter_base_x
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

        print(f"\n=== {args.stage} curriculum {lvl['name']} "
              f"{ {k: v for k, v in lvl.items() if k != 'name'} } ===")
        consec = 0
        used = 0
        chunk = args.level_chunk
        promoted = False
        while used < args.level_budget:
            model.learn(total_timesteps=chunk, callback=agg_log,
                        reset_num_timesteps=(model.num_timesteps == 0),
                        progress_bar=False)
            used += chunk
            ev = evaluate_model(model, eval_cfg, n_episodes=args.eval_eps,
                                seed_base=20000 + used, jitter=args.eval_jitter)
            history.append(dict(level=lvl["name"], steps_in_level=used,
                                total_steps=int(model.num_timesteps), **ev))
            print(f"  {lvl['name']} steps={used:>7} "
                  f"place={ev['place_rate']*100:5.1f}% "
                  f"nonstop={ev['nonstop_rate']*100:5.1f}% "
                  f"err={ev['mean_err']:.3f}")
            # keep the best model across ALL levels: prefer a deeper (harder)
            # level, then a higher place-rate, so a promoted intermediate is
            # never lost even if later levels degrade the policy.
            key = (li, ev["place_rate"])
            if key > best_key and ev["place_rate"] > 0:
                best_key = key
                model.save(best_final_path)
            if ev["place_rate"] >= args.promote_thresh:
                consec += 1
                if consec >= 2:
                    promoted = True
                    break
            else:
                consec = 0
        status = "PROMOTED" if promoted else "BUDGET-EXHAUSTED"
        print(f"  -> {lvl['name']} {status} after {used} steps")
        if not promoted and args.stop_on_fail:
            print(f"  stopping curriculum: {lvl['name']} not solved within "
                  f"its budget.")
            break

    model_path = os.path.join(OUT, f"ppo_{tag}.zip")
    # Prefer the best model seen (deepest level, then highest rate) over the
    # end-of-run weights, which may have drifted after a transient peak.
    if best_key[1] > 0 and os.path.exists(best_final_path):
        import shutil
        shutil.copyfile(best_final_path, model_path)
        print(f"using best model: level_index={best_key[0]} "
              f"place_rate={best_key[1]:.2f}")
        os.remove(best_final_path)
    else:
        model.save(model_path)
    agg_log.save(os.path.join(OUT, f"train_log_{tag}.npz"))
    with open(os.path.join(OUT, f"curriculum_{tag}.json"), "w") as f:
        json.dump(history, f, indent=2)
    if venv is not None:
        venv.close()
    print(f"\nsaved model -> {model_path}")
    if args.plots:
        _plot_training(os.path.join(OUT, f"train_log_{tag}.npz"),
                       os.path.join(OUT, f"train_curve_{tag}.png"))
        _plot_curriculum(history,
                         os.path.join(OUT, f"curriculum_curve_{tag}.png"))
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
    for k, lbl in [("place", "place"), ("nonstop", "non-stop"),
                   ("task", "task")]:
        r = roll(d[k])
        axs[1].plot(t[-len(r):], r, label=lbl)
    axs[1].set_title("success rate (rolling)")
    axs[1].set_xlabel("timesteps")
    axs[1].set_ylim(-0.05, 1.05)
    axs[1].legend()
    fig.tight_layout()
    fig.savefig(out_png, dpi=110)
    plt.close(fig)
    print(f"saved training curve -> {out_png}")


def _plot_curriculum(history, out_png):
    if not history:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ts = [h["total_steps"] for h in history]
    pr = [h["place_rate"] for h in history]
    ns = [h["nonstop_rate"] for h in history]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(ts, pr, "-o", label="place rate")
    ax.plot(ts, ns, "-s", label="non-stop rate")
    # mark level boundaries
    seen = set()
    for h in history:
        if h["level"] not in seen:
            seen.add(h["level"])
            ax.axvline(h["total_steps"], ls=":", c="gray", alpha=0.5)
            ax.text(h["total_steps"], 1.02, h["level"], fontsize=8)
    ax.set_xlabel("total timesteps")
    ax.set_ylabel("eval success rate")
    ax.set_ylim(-0.05, 1.1)
    ax.legend()
    ax.set_title("curriculum progression")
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
    p.add_argument("--reward_mode", default="R0", choices=["R0", "R1", "R2"])
    p.add_argument("--init_model", default=None,
                   help="warm-start weights (within-stage reuse only)")
    p.add_argument("--promote_metric", default="place_rate",
                   help="eval metric for promotion/best (e.g. "
                        "gentle_nonstop_rate)")
    p.add_argument("--w_vel", type=float, default=-1.0,
                   help="override R2 velocity-penalty weight (<0 = keep config)")
    p.add_argument("--vel_tol", type=float, default=-1.0,
                   help="override R2 velocity tolerance (<0 = keep config)")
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
    p.add_argument("--stop_on_fail", action="store_true",
                   help="stop the curriculum if a Level is not solved")
    return p


if __name__ == "__main__":
    args = build_parser().parse_args()
    if args.curriculum:
        train_curriculum(args)
    else:
        train(args)
