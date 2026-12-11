"""PPO training for the non-stop placement task (CPU only).

One training script for all stages; the stage and all experiment conditions
come from config.py / CLI args so no per-experiment file is duplicated.

CPU is forced explicitly, PyTorch threads are capped, rendering is disabled
during training (no renderer is created unless evaluate.py asks for one).
"""
import os
import argparse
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


def train(args):
    torch.set_num_threads(max(1, args.torch_threads))
    cfg = Config(stage=args.stage, arm_control=args.arm_control,
                 stage2_speed=args.speed, seed=args.seed)
    cfg_dict = cfg.__dict__.copy()

    fns = [make_env_fn(cfg_dict, args.seed + i) for i in range(args.nenvs)]
    venv = DummyVecEnv(fns) if args.nenvs == 1 else SubprocVecEnv(fns)

    model = PPO(
        "MlpPolicy", venv, device="cpu", seed=args.seed,
        n_steps=args.n_steps, batch_size=args.batch_size, n_epochs=args.n_epochs,
        gamma=0.99, gae_lambda=0.95, clip_range=0.2, ent_coef=args.ent_coef,
        learning_rate=3e-4,
        policy_kwargs=dict(net_arch=[128, 128]),
        verbose=1,
    )
    cb = SuccessLogger()
    model.learn(total_timesteps=args.timesteps, callback=cb,
                progress_bar=False)

    tag = f"{args.stage}_{args.arm_control}_s{args.seed}"
    model_path = os.path.join(OUT, f"ppo_{tag}.zip")
    model.save(model_path)
    cb.save(os.path.join(OUT, f"train_log_{tag}.npz"))
    venv.close()
    print(f"saved model -> {model_path}")
    if args.plots:
        _plot_training(os.path.join(OUT, f"train_log_{tag}.npz"),
                       os.path.join(OUT, f"train_curve_{tag}.png"))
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


def build_parser():
    p = argparse.ArgumentParser(description="PPO training (CPU)")
    p.add_argument("--stage", default="stage1",
                   choices=["stage1", "stage2", "stage3"])
    p.add_argument("--arm_control", default="workspace",
                   choices=["workspace", "joint"])
    p.add_argument("--speed", type=float, default=0.2,
                   help="constant base speed for stage2")
    p.add_argument("--timesteps", type=int, default=30000)
    p.add_argument("--nenvs", type=int, default=4)
    p.add_argument("--n_steps", type=int, default=1024)
    p.add_argument("--batch_size", type=int, default=512)
    p.add_argument("--n_epochs", type=int, default=6)
    p.add_argument("--torch_threads", type=int, default=1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--ent_coef", type=float, default=0.01)
    p.add_argument("--plots", action="store_true")
    return p


if __name__ == "__main__":
    train(build_parser().parse_args())
