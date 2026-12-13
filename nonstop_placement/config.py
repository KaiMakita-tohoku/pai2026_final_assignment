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

    # Stage 1 fixes the base. It must start ALONGSIDE the target so the arm can
    # actually reach the placement point (the arm reach is ~0.7 m, the target
    # is ~1.3 m from the origin). This x puts the target within the arm's
    # workspace. Stage 2/3 start at the origin and drive up to the table.
    stage1_base_x: float = 1.2
    # Stage-1 curriculum: fraction of the way the arm starts from the carry
    # pose toward a placement-ready pose above the target (0 = full carry pose,
    # 1 = already above the target). Makes the fixed-base placement explorable
    # without changing the carry pose used for driving in stages 2/3.
    stage1_start_reach: float = 0.95

    # ---- curriculum (shared controls for stage1/2/3 starts) ----
    # These are set per Level by train.py; one env serves every Level so no
    # per-Level files exist. Defaults reproduce the "hardest" (final) setting.
    #   start_reach:  arm starts this fraction toward the placement pose
    #                 (overrides stage1_start_reach when >= 0; -1 = disabled).
    #   start_base_x: base start x for stage2/3 (meters). The base must still
    #                 physically reach alongside the target. -1 = stage default.
    #   start_offset_from_target: if set (>0), start_base_x is computed as
    #                 (target_x - this) so the base begins this far before the
    #                 target measured along the drive axis.
    #   start_jitter_*: small uniform randomization of the start, used ONLY to
    #                 measure robustness (kept within physically placeable bounds).
    curr_start_reach: float = -1.0
    curr_base_x: float = -1.0
    curr_offset_from_target: float = -1.0
    curr_jitter_base_x: float = 0.0    # m, +/- uniform on base start x
    curr_jitter_reach: float = 0.0     # +/- uniform on start_reach fraction
    curr_jitter_target_x: float = 0.0  # m, +/- uniform on target x (eval only)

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
    # angular-speed ceiling (rad/s) for an UPRIGHT settled placement (R3). Set
    # from the scripted reference (it settles near 0 rad/s); not tuned to a
    # trained model.
    settle_angvel: float = 0.5
    release_gap: float = 0.015         # m, finger->object clearance for release
    goal_radius: float = 0.15          # m, base reaches goal within this
    # placement must satisfy all conditions for this many consecutive control
    # steps before being counted a success (stability, not a single frame).
    place_hold_steps: int = 6          # 6 steps / 20 Hz = 0.3 s
    # ---- gentle-placement thresholds (validated against the scripted nonstop
    # reference: it releases at |vxy|~0.10, |vz|~0.05, bottom gap ~0.005 m,
    # slide ~0.003 m, tilt ~11 deg at 0.2 m/s, so these are achievable). A
    # GENTLE placement additionally requires a low-velocity, low, upright,
    # non-sliding release -- i.e. the object is set down, not dropped/thrown. ----
    gentle_vxy_tol: float = 0.12       # m/s, object world horizontal speed
    gentle_vz_tol: float = 0.10        # m/s, object world vertical speed
    gentle_bottom_gap_tol: float = 0.02   # m, object bottom above table top
    gentle_tilt_tol_deg: float = 20.0  # deg, object tilt from upright
    gentle_slide_tol: float = 0.02     # m, horizontal slide after table contact
    # Section 2.4: split the gentle placement bonus -- pay (1-frac) at settle,
    # defer `frac` until the object stays gently placed for gentle_hold_steps
    # more, so a later slide/topple forfeits the deferred part.
    gentle_hold_frac: float = 0.5
    gentle_hold_steps: int = 20        # control steps (=1.0 s at 20 Hz)

    # ---- non-stop definition ----
    # During the placement interval the base translational speed must stay at
    # or above this value. Pure rotation does not count: we check |vx,vy|.
    nonstop_min_speed: float = 0.08    # m/s minimum forward speed
    # Placement interval = from when EE first enters this radius of the target
    # until the object is released. Defined explicitly, never tuned post-hoc.
    place_interval_radius: float = 0.20
    # Initial-acceleration window excluded from the WHOLE-TASK non-stop metrics
    # (fixed in advance, never tuned to results).
    accel_exclude_s: float = 1.0       # seconds from episode start to ignore

    # ---- collision classification ----
    # Normal-force threshold (N) above which a robot/table or robot/object
    # contact is treated as a harmful collision. Light grazes below this are
    # physically admissible and do not fail the task, but still earn a small
    # shaped penalty so the policy learns to avoid them.
    collision_force_thresh: float = 8.0
    w_collision_soft: float = 0.2      # small penalty for a light contact
    # Harmful-collision handling:
    #   "per_step"  - subtract w_collision every step a harmful contact occurs
    #                 (large magnitudes if contact persists).
    #   "terminate" - subtract w_collision ONCE and end the episode. A small
    #                 remaining-time penalty is added so ending early by
    #                 crashing is not a cheap way to dodge the time penalty.
    collision_mode: str = "terminate"

    # ---- reward weights ----
    w_place_progress: float = 3.0      # potential-based approach to target
    w_goal_progress: float = 0.8       # potential-based approach to goal (gated)
    w_place_success: float = 20.0      # one-time placement bonus
    w_goal_success: float = 15.0       # one-time goal-reached bonus
    # One-time bonus awarded only when a placement SUCCEEDS *and* the non-stop
    # condition held throughout the placement interval (base never dropped
    # below nonstop_min_speed). This makes a correct non-stop placement clearly
    # out-score an otherwise-identical stop-and-place, without a raw speed
    # reward (which would tempt the policy to skip placing). Awarded once.
    w_nonstop_bonus: float = 10.0
    w_collision: float = 8.0           # penalty per collision event
    w_bad_release: float = 10.0        # penalty for releasing far/high/fast
    w_drop: float = 12.0               # penalty for dropping the object
    w_stop: float = 0.05               # penalty for being slow (stage3 only)
    w_time: float = 0.02               # per-step time penalty
    w_place_speed: float = 0.15        # reward low object speed near target
    w_reach: float = 0.15              # dense proximity bonus: EE near target
    # "Place readiness" open bonus: a dense, bounded reward for OPENING the
    # gripper precisely when a release would be good -- EE within the placement
    # radius of the target, the (estimated) object low (just above the rest
    # height) and slow. This is pure SHAPING: it only pays out in the same
    # configuration the existing bad_release/drop penalties would NOT fire, so
    # it cannot reward a bad release or relax any success criterion. It gives
    # the policy a gradient toward opening (otherwise opening is only ever
    # punished early), breaking the "play safe, stay closed" local optimum.
    # Off (0.0) leaves behaviour identical to before.
    w_place_ready_open: float = 12.0   # reward opening when placement-ready
    # Action-level opening gradient. The open bonus above is gated on the
    # ACHIEVED gripper width, so it pays nothing until the gripper is already
    # opening -- it cannot pull a clamped-shut policy off the "stay closed"
    # local optimum. This term rewards a positive COMMANDED open action while
    # the EE is horizontally over the target and not high, so the policy gets a
    # gradient to START opening as it descends. It is small and gated to the
    # safe-release region, so it cannot farm or cause a bad release. Off (0.0)
    # reproduces prior behaviour.
    w_open_action: float = 4.0
    # Descent gradient: reward lowering the held (estimated) object toward the
    # table rest height once horizontally aligned over the target, so the arm
    # does not hover above the table. Potential-based on the height gap so it
    # cannot be farmed by bobbing. Off (0.0) reproduces prior behaviour.
    w_descend: float = 2.0
    # One-time bonus for a GOOD release (EE at target, object low/slow): the
    # positive counterpart to w_bad_release. Fires once at the release event in
    # the safe pose, so it cannot be farmed and never rewards a bad release.
    w_good_release: float = 8.0        # one-time bonus for releasing well-timed
    # One-time COST (R1/R2) for a non-gentle release: proportional to how far
    # the release vxy / vz / tilt exceed the gentle tolerances, so opening the
    # gripper while the object is still moving or tilting is net-negative. This
    # targets the observed "open early -> object tumbles" failure directly.
    w_release_tip: float = 6.0
    # Dense "keep the object upright" shaping near the target before release
    # (R1/R2). Targets the identified tilted-release failure. Estimated tilt
    # from EE pose; gated near target so it cannot be farmed by hovering.
    w_upright: float = 1.0

    # ---- reward mode (R0/R1/R2), switchable without code duplication ----
    #   R0: current reward (place_success + nonstop_bonus regardless of how the
    #       object was released; a fast drop that lands in tolerance still wins).
    #   R1: integrity fix -- the big one-time bonuses require a GENTLE release.
    #       A non-gentle release gets only a small partial-credit placement
    #       reward (useful early-learning signal) and NO nonstop_bonus, so a
    #       gentle place strictly out-scores a fast drop.
    #   R2: R1 plus a near-target world-horizontal-speed penalty on the
    #       estimated object (encourages cancelling base velocity with the arm
    #       so the release is slow), active only near the target.
    #   R3: R1/R2 gentle logic PLUS a structural fix -- a placement only counts
    #       (_placed) when the object is UPRIGHT and not spinning (tilt and
    #       angular speed gated), so a tipped-over object earns NO placement /
    #       partial / goal credit. Targets the observed tip-and-slide loophole.
    reward_mode: str = "R0"
    # R3-O (oracle observation): when True, the observation is augmented with
    # the object's world up-vector (3 values = body-frame Z axis expressed in
    # world coords, i.e. xmat column 2). This is an ORACLE signal taken from sim
    # truth, added because the base observation contains NO object-orientation
    # cue, so a friction-grasped cuboid can hang/tip sideways with the policy
    # blind to it. Labelled oracle in the report; kept OFF for R0..R3 so those
    # stay comparable on the original observation.
    obs_object_up: bool = False
    # R1: placement bonus split into gentle vs non-gentle (partial credit).
    w_place_gentle: float = 20.0       # one-time bonus for a GENTLE placement
    w_place_partial: float = 4.0       # one-time partial credit for a non-gentle
    #                                    (fast/dropped) placement in tolerance
    # R2: near-target world horizontal speed penalty (quadratic above v_tol).
    w_vel: float = 2.0                 # penalty weight
    vel_tol: float = 0.10              # m/s, allowed world horizontal speed
    vel_radius: float = 0.20           # m, EE->target radius where it is active

    # ---- randomization (stage4, off by default) ----
    randomize: bool = False
    rand_base_xy: float = 0.0
    rand_base_yaw: float = 0.0
    rand_table_xy: float = 0.0
    rand_target_xy: float = 0.0

    seed: int = 0

    # ---- Reference State Initialization (RSI) ----
    # With probability rsi_prob, reset() restores a scripted-reference physical
    # state (from rsi_states_path) to seed exploration of the pre-contact /
    # pre-release regime. No past reward is granted at an RSI start. Final
    # evaluation sets rsi_prob=0 (normal starts only).
    rsi_prob: float = 0.0
    # saved by evaluate.py --mode gen_rsi into outputs/ (module-relative path
    # resolved in env.py); previously defaulted to the module dir where the
    # file does not live, so the RSI pool loaded EMPTY -- fixed here.
    rsi_states_path: str = "outputs/rsi_states.npz"
    rsi_jitter: float = 0.02           # rad, small arm-target jitter at RSI

    def resolved(self):
        return asdict(self)


# Carry pose: arm joint angles that hold the object stably above the chassis.
# Validated in the Stage 0 checks: the object stays grasped (drift < 1 cm)
# through hard base acceleration. The arm points forward here (well clear of
# joint limits). Stage 1 optionally starts the arm part-way toward the target
# (see stage1_start_reach) so the fixed-base placement is explorable.
CARRY_POSE = {
    "j_yaw": 0.0,
    "j_shoulder": -0.55,
    "j_elbow": 1.15,
    "j_wrist": -0.60,
}
GRIP_CLOSED = -0.04    # tendon target that firmly preloads the object
GRIP_OPEN = 0.01

# Known grasp geometry: while the object is held, its position/velocity are
# ESTIMATED from the end-effector forward kinematics plus this fixed offset of
# the object centre relative to the EE site (expressed in the EE/world frame;
# the grasp keeps the object axis-aligned with the EE here). On real hardware
# this stands in for "object pose from gripper pose + known grasp transform".
# Measured at the settled carry pose (object centre coincides with the EE
# site to within ~1 mm), so the offset is ~0.
GRASP_OFFSET = (0.0, 0.0, 0.0)

