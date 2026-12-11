"""Central configuration for the non-stop placement task.

Everything that differs between stages / experiment conditions lives here as
plain dataclass fields. Stages are selected by name (CLI arg --stage), reward
weights and physics are shared across stages so no code is duplicated per
experiment.
"""
from dataclasses import dataclass, field, asdict
import numpy as np


@dataclass
class Config:
    # ---- model / timing ----
    model_path: str = "model.xml"      # resolved relative to this file's dir
    sim_timestep: float = 0.002        # MuJoCo physics step (from model.xml)
    control_hz: float = 20.0           # policy control frequency
    max_seconds: float = 16.0          # episode time limit

    # ---- stage selection ----
    # stage1: base fixed, learn arm+gripper placement
    # stage2: base rolls at a constant speed (scripted), learn arm+gripper
    # stage3: single policy controls base+arm+gripper (full task)
    stage: str = "stage3"

    # Constant forward speed used in stage2 (m/s). Overridable from CLI.
    stage2_speed: float = 0.2

    # ---- action space ----
    # Arm control mode: "joint" (direct joint position targets) or
    # "workspace" (policy commands EE dx,dy,dz,dpitch; IK solves joints).
    arm_control: str = "workspace"
    # Per-control-step limits (scaling of the normalized [-1,1] action).
    ee_pos_step: float = 0.03          # m per control step (workspace mode)
    ee_pitch_step: float = 0.15        # rad per control step (workspace mode)
    joint_step: float = 0.12           # rad per control step (joint mode)
    grip_rate: float = 0.06            # m per control step for gripper
    wheel_speed_max: float = 8.0       # rad/s wheel command (stage3)

    # ---- geometry (meters), must match model.xml markers ----
    place_target: tuple = (1.2, 0.52, 0.42)   # on table top, safely inside edge
    final_goal: tuple = (2.6, 0.0, 0.02)
    table_top_z: float = 0.37
    object_half_z: float = 0.04

    # ---- success thresholds ----
    place_xy_tol: float = 0.06         # m, horizontal placement tolerance
    place_z_tol: float = 0.05          # m, vertical tolerance above table
    settle_speed: float = 0.05         # m/s, object considered "settled" below
    release_gap: float = 0.015         # m, finger->object clearance for release
    goal_radius: float = 0.15          # m, base reaches goal within this

    # ---- non-stop definition ----
    # During the placement interval the base translational speed must stay at
    # or above this value. Pure rotation does not count: we check |vx,vy|.
    nonstop_min_speed: float = 0.08    # m/s minimum forward speed
    # Placement interval = from when EE first enters this radius of the target
    # until the object is released. Defined explicitly, never tuned post-hoc.
    place_interval_radius: float = 0.20

    # ---- reward weights ----
    w_place_progress: float = 1.0      # potential-based approach to target
    w_goal_progress: float = 0.8       # potential-based approach to goal (gated)
    w_place_success: float = 20.0      # one-time placement bonus
    w_goal_success: float = 15.0       # one-time goal-reached bonus
    w_collision: float = 8.0           # penalty per collision event
    w_bad_release: float = 10.0        # penalty for releasing far/high/fast
    w_drop: float = 12.0               # penalty for dropping the object
    w_stop: float = 0.05               # penalty for being slow (stage3 only)
    w_time: float = 0.02               # per-step time penalty
    w_place_speed: float = 0.5         # reward low object speed near target

    # ---- randomization (stage4, off by default) ----
    randomize: bool = False
    rand_base_xy: float = 0.0
    rand_base_yaw: float = 0.0
    rand_table_xy: float = 0.0
    rand_target_xy: float = 0.0

    seed: int = 0

    def resolved(self):
        return asdict(self)


# Carry pose: arm joint angles that hold the object stably above the chassis.
# Found by the Stage 0 physics check (see evaluate.py --mode grasp_check).
CARRY_POSE = {
    "j_yaw": 0.0,
    "j_shoulder": -0.55,
    "j_elbow": 1.15,
    "j_wrist": -0.60,
}
GRIP_CLOSED = -0.04    # tendon target that firmly preloads the object
GRIP_OPEN = 0.01
