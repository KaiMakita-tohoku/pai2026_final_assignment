"""Non-stop placement environment (single file, all stages).

A mobile manipulator carries a grasped cuboid, drives alongside a table, and
places the object on a target without stopping, then continues to a goal.

Stage is selected by Config.stage; one env class serves all stages so no code
is duplicated per experiment.

Three information channels are kept strictly separate:
  * POLICY OBSERVATION - only quantities a real robot could measure/estimate:
    base odometry, joint encoders, forward kinematics, Jacobian EE velocity,
    gripper width, target/goal as known relative coordinates.
  * LEARNING REWARD - while the object is grasped, its position/velocity are
    ESTIMATED from the EE forward kinematics + the known grasp offset
    (_obj_est_pos / _obj_est_vel), not read from the simulator. After release
    the object is no longer attached to the EE, so the pre-release shaping
    terms (place approach, place speed) simply stop; the one-time placement
    and goal bonuses are events, and the post-release drop/settle checks that
    use ground truth are SUCCESS/EVALUATION signals, not shaped reward.
  * SUCCESS JUDGING / EVALUATION / DEBUG - may use simulator ground-truth
    object pose, velocity and contact data (_obj_pos / _obj_vel / contacts).
"""
import os
import numpy as np
import mujoco
import gymnasium as gym
from gymnasium import spaces

from config import Config, CARRY_POSE, GRIP_CLOSED, GRIP_OPEN, GRASP_OFFSET

ARM_JOINTS = ["j_yaw", "j_shoulder", "j_elbow", "j_wrist"]


def q_tol(x, tol):
    """Smooth quality in [0,1]: 1 at/below tolerance, 0 at/above twice it."""
    return float(np.clip(1.0 - max(0.0, x - tol) / tol, 0.0, 1.0))


class NonStopPlacementEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 20}

    def __init__(self, config: Config | None = None, render_mode=None):
        super().__init__()
        self.cfg = config or Config()
        self.render_mode = render_mode
        here = os.path.dirname(os.path.abspath(__file__))
        self.model = mujoco.MjModel.from_xml_path(
            os.path.join(here, self.cfg.model_path))
        self.data = mujoco.MjData(self.model)

        self.n_substeps = max(1, int(round(
            (1.0 / self.cfg.control_hz) / self.cfg.sim_timestep)))
        self.max_steps = int(self.cfg.max_seconds * self.cfg.control_hz)

        self._cache_ids()
        self._arm_target = np.array([CARRY_POSE[j] for j in ARM_JOINTS])
        self._grip_target = GRIP_CLOSED
        self._released = False
        self._wheel_l_cmd = 0.0
        self._wheel_r_cmd = 0.0
        mujoco.mj_forward(self.model, self.data)
        self._build_spaces()

        self._renderer = None
        # RSI state pool (loaded once, reused every reset). Empty if disabled or
        # the file is missing (then reset uses normal starts).
        self._rsi_pool = []
        self._rsi_used = False
        if self.cfg.rsi_prob > 0 and self.cfg.rsi_states_path:
            p = self.cfg.rsi_states_path
            if not os.path.isabs(p):
                p = os.path.join(here, p)
            if os.path.exists(p):
                d = np.load(p, allow_pickle=True)
                self._rsi_pool = list(d["states"])

    # ---------- id caching ----------
    def _cache_ids(self):
        m = self.model
        self.jid = {n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)
                    for n in ARM_JOINTS + ["base_free", "object_free",
                                           "finger_left", "finger_right",
                                           "wheel_left", "wheel_right"]}
        self.qadr = {n: m.jnt_qposadr[i] for n, i in self.jid.items()}
        self.dadr = {n: m.jnt_dofadr[i] for n, i in self.jid.items()}
        self.aid = {n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, n)
                    for n in ["a_wheel_left", "a_wheel_right", "a_yaw",
                              "a_shoulder", "a_elbow", "a_wrist", "a_grip"]}
        self.sid_ee = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "ee")
        self.bid_base = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "base")
        self.bid_obj = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "object")
        self.mocap_target = m.body_mocapid[
            mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "place_target")]
        self.mocap_goal = m.body_mocapid[
            mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "final_goal")]
        self.gid_obj = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "object")
        self.gid_floor = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        self.gid_table_top = mujoco.mj_name2id(
            m, mujoco.mjtObj.mjOBJ_GEOM, "table_top")
        # geoms that belong to the robot (for collision detection)
        self.robot_geoms = set()
        for gi in range(m.ngeom):
            bi = m.geom_bodyid[gi]
            name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, bi) or ""
            if name in ("base", "wheel_left", "wheel_right", "arm_mount",
                        "link0", "link1", "link2", "link3", "palm",
                        "finger_left", "finger_right"):
                self.robot_geoms.add(gi)
        self.finger_geoms = {
            mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "finger_left"),
            mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "finger_right")}
        self.table_geoms = set(
            gi for gi in range(m.ngeom)
            if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY,
                                  m.geom_bodyid[gi]) or "") == "table")
        self.wheel_geoms = {
            mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n)
            for n in ("chassis",)}  # caster/wheel floor contact is allowed

    # ---------- spaces ----------
    def _build_spaces(self):
        # Action layout depends on arm control mode and stage.
        # base: [v_forward, w_turn] only in stage3 (else scripted/fixed)
        # arm : workspace -> [dx,dy,dz,dpitch] ; joint -> 4 joint deltas
        # grip: [open_close]
        self.use_base = (self.cfg.stage == "stage3")
        n_arm = 4
        n = (2 if self.use_base else 0) + n_arm + 1
        self.action_space = spaces.Box(-1.0, 1.0, (n,), np.float32)

        obs_dim = self._obs().shape[0]
        self.observation_space = spaces.Box(
            -np.inf, np.inf, (obs_dim,), np.float32)

    # ---------- helpers ----------
    def _base_pose(self):
        """Base x,y and yaw from odometry-equivalent quantities."""
        p = self.data.xpos[self.bid_base]
        quat = self.data.xquat[self.bid_base]
        # yaw from quaternion
        w, x, y, z = quat
        yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        return p[0], p[1], yaw

    def _base_vel(self):
        v = self.data.qvel[self.dadr["base_free"]:self.dadr["base_free"] + 6]
        return v[:3].copy(), v[3:6].copy()  # linear, angular (world)

    def _ee_pos(self):
        return self.data.site_xpos[self.sid_ee].copy()

    def _ee_vel(self):
        Jp = np.zeros((3, self.model.nv))
        mujoco.mj_jacSite(self.model, self.data, Jp, None, self.sid_ee)
        return Jp @ self.data.qvel

    def _grip_width(self):
        return (self.data.qpos[self.qadr["finger_left"]] +
                self.data.qpos[self.qadr["finger_right"]])

    def _obj_pos(self):          # ground truth, judging/eval only
        return self.data.xpos[self.bid_obj].copy()

    def _obj_vel(self):          # ground truth world LINEAR velocity (eval only)
        # mj_objectVelocity returns the 6D spatial velocity of the body frame
        # in the WORLD frame (flg_local=0) as [angular(3), linear(3)]. cvel is
        # in a com-based frame and is not the world object-centre velocity, so
        # we use mj_objectVelocity for a correct world-frame linear velocity.
        v6 = np.zeros(6)
        mujoco.mj_objectVelocity(self.model, self.data,
                                 mujoco.mjtObj.mjOBJ_BODY, self.bid_obj,
                                 v6, 0)
        return v6[3:6].copy()

    def _obj_angvel(self):       # ground truth world ANGULAR velocity (eval)
        v6 = np.zeros(6)
        mujoco.mj_objectVelocity(self.model, self.data,
                                 mujoco.mjtObj.mjOBJ_BODY, self.bid_obj,
                                 v6, 0)
        return v6[0:3].copy()

    def _obj_lowest_z(self):
        """True height of the object's lowest corner, accounting for its
        orientation (a cuboid). Used for the bottom-gap / penetration checks so
        a tilted object is evaluated correctly (Section 4.2)."""
        R = self.data.xmat[self.bid_obj].reshape(3, 3)
        c = self.data.xpos[self.bid_obj]
        hx, hy, hz = self.model.geom_size[self.gid_obj]
        # 8 corners in body frame -> world z; take the minimum
        lowest = np.inf
        for sx in (-1, 1):
            for sy in (-1, 1):
                for sz in (-1, 1):
                    corner = c + R @ np.array([sx * hx, sy * hy, sz * hz])
                    lowest = min(lowest, corner[2])
        return float(lowest)

    def _obj_est_pos(self):
        """Estimated object centre while grasped: EE FK + known grasp offset.

        Realistic signal for the learning reward (no simulator object truth).
        Valid only while the object is held; meaningless after release, where
        the reward terms that use it are no longer applied.
        """
        return self._ee_pos() + np.asarray(GRASP_OFFSET)

    def _obj_est_vel(self):
        """Estimated object linear velocity while grasped = EE velocity.

        The grasp is rigid, so the object moves with the EE; EE velocity comes
        from the Jacobian and joint/base velocities (all measurable).
        """
        return self._ee_vel()

    def _target(self):
        return self.data.mocap_pos[self.mocap_target].copy()

    def _goal(self):
        return self.data.mocap_pos[self.mocap_goal].copy()

    # ---------- observation (realistic sensors only) ----------
    def _obs(self):
        bx, by, byaw = self._base_pose()
        lin, ang = self._base_vel()
        goal = self._goal()
        target = self._target()
        # express goal/target in base frame (relative, like a known map)
        c, s = np.cos(-byaw), np.sin(-byaw)
        def to_base(px, py):
            dx, dy = px - bx, py - by
            return c * dx - s * dy, s * dx + c * dy
        gx_b, gy_b = to_base(goal[0], goal[1])
        tx_b, ty_b = to_base(target[0], target[1])

        arm_q = np.array([self.data.qpos[self.qadr[j]] for j in ARM_JOINTS])
        arm_qd = np.array([self.data.qvel[self.dadr[j]] for j in ARM_JOINTS])
        ee = self._ee_pos()
        # EE relative to base frame
        eex_b, eey_b = to_base(ee[0], ee[1])
        ee_vel = self._ee_vel()
        # EE position relative to target (the key error signal)
        ee_to_tgt = target - ee

        parts = [
            [bx, by, np.sin(byaw), np.cos(byaw)],      # base odom pose
            lin[:2], [ang[2]],                          # base vel (vx,vy,wz)
            [gx_b, gy_b],                               # goal rel (base frame)
            [tx_b, ty_b, target[2]],                    # target rel + height
            arm_q, arm_qd,                              # joint encoders
            [eex_b, eey_b, ee[2]],                      # FK EE pos
            ee_vel,                                     # Jacobian EE vel
            ee_to_tgt,                                  # EE->target error
            [self._grip_width()],                       # gripper width
            [float(self._released)],                    # own release latch
        ]
        if self.cfg.obs_object_up:
            # ORACLE: object world up-vector (body Z axis in world coords).
            # The base observation has no object-orientation cue; this lets the
            # policy perceive (and correct) tilt. Clearly an oracle signal.
            up = self.data.xmat[self.bid_obj].reshape(3, 3)[:, 2]
            parts.append(up.astype(np.float32))
        obs = np.concatenate(parts).astype(np.float32)
        return obs

    # ---------- IK for workspace control ----------
    def _ik_step(self, dpos):
        """Move EE by dpos (world frame) via damped least squares, write qpos."""
        dofs = [self.dadr[j] for j in ARM_JOINTS]
        Jp = np.zeros((3, self.model.nv))
        mujoco.mj_jacSite(self.model, self.data, Jp, None, self.sid_ee)
        J = Jp[:, dofs]
        dq = J.T @ np.linalg.solve(J @ J.T + 1e-3 * np.eye(3), dpos)
        for k, j in enumerate(ARM_JOINTS):
            lo, hi = self.model.jnt_range[self.jid[j]]
            self._arm_target[k] = np.clip(self._arm_target[k] + dq[k], lo, hi)

    def _reset_ik(self, target_xyz):
        """Multi-seed damped-least-squares IK used only at reset (Stage-1
        curriculum). Returns arm joint angles putting the EE at target_xyz;
        does not disturb sim state beyond what reset already rewrites."""
        qsave = self.data.qpos.copy()
        dofs = [self.dadr[j] for j in ARM_JOINTS]
        seeds = [[1.6, -0.6, 1.3, -0.6], [1.4, -0.3, 1.0, -0.6],
                 [1.8, -0.9, 1.6, -0.6]]
        best_q, best_e = None, 1e9
        for s in seeds:
            for j, v in zip(ARM_JOINTS, s):
                self.data.qpos[self.qadr[j]] = v
            for _ in range(80):
                mujoco.mj_forward(self.model, self.data)
                err = target_xyz - self.data.site_xpos[self.sid_ee]
                if np.linalg.norm(err) < 8e-4:
                    break
                Jp = np.zeros((3, self.model.nv))
                mujoco.mj_jacSite(self.model, self.data, Jp, None, self.sid_ee)
                J = Jp[:, dofs]
                dq = J.T @ np.linalg.solve(J @ J.T + 1e-3 * np.eye(3), err)
                for k, j in enumerate(ARM_JOINTS):
                    lo, hi = self.model.jnt_range[self.jid[j]]
                    self.data.qpos[self.qadr[j]] = np.clip(
                        self.data.qpos[self.qadr[j]] + 0.5 * dq[k], lo, hi)
            mujoco.mj_forward(self.model, self.data)
            e = float(np.linalg.norm(target_xyz - self.data.site_xpos[self.sid_ee]))
            if e < best_e:
                best_e = e
                best_q = np.array([self.data.qpos[self.qadr[j]]
                                   for j in ARM_JOINTS])
        self.data.qpos[:] = qsave
        return best_q

    # ---------- Reference State Initialization (RSI) support ----------
    def capture_state(self):
        """Full physical + env-internal snapshot for RSI. Physics via MuJoCo's
        standedized full state (qpos/qvel/act/ctrl/mocap/time/warm-start); env
        internals needed to reproduce the transition and reward are copied
        separately. Used ONLY to seed episodes, never as an action source."""
        size = mujoco.mj_stateSize(self.model,
                                   mujoco.mjtState.mjSTATE_FULLPHYSICS)
        phys = np.zeros(size)
        mujoco.mj_getState(self.model, self.data,
                           phys, mujoco.mjtState.mjSTATE_FULLPHYSICS)
        return dict(
            phys=phys,
            arm_target=self._arm_target.copy(),
            grip_target=float(self._grip_target),
            wheel_l=float(self._wheel_l_cmd),
            wheel_r=float(self._wheel_r_cmd),
            prev_height_gap=float(self._prev_height_gap),
            prev_place_dist=float(self._prev_place_dist),
            prev_goal_dist=float(self._prev_goal_dist),
        )

    def _restore_state(self, s):
        """Restore a captured RSI state. Latches that would hand out past
        reward (released/placed/rewarded/interval) are deliberately NOT set, so
        RSI never grants prior success reward (Section 5.2/5.5)."""
        mujoco.mj_setState(self.model, self.data, s["phys"],
                           mujoco.mjtState.mjSTATE_FULLPHYSICS)
        mujoco.mj_forward(self.model, self.data)
        self._arm_target = np.asarray(s["arm_target"]).copy()
        self._grip_target = s["grip_target"]
        self._wheel_l_cmd = s["wheel_l"]
        self._wheel_r_cmd = s["wheel_r"]
        self._prev_height_gap = s["prev_height_gap"]
        # distance baselines use the restored geometry so progress is measured
        # from here, not handed out retroactively.
        self._prev_place_dist = self._obj_est_target_dist()
        self._prev_goal_dist = self._base_goal_dist()

    # ---------- reset ----------
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        rng = self.np_random
        mujoco.mj_resetData(self.model, self.data)

        cfg = self.cfg
        # ---- base start pose (curriculum-aware) ----
        # Stage 1 fixes the base alongside the target. Stage 2/3 start the base
        # at a curriculum x (near the target early, at the origin at the final
        # Level) and drive to the table. A tiny jitter is used only to probe
        # robustness; it stays within physically placeable bounds.
        tgt = np.array(cfg.place_target, float)
        if cfg.stage == "stage1":
            base_x = cfg.stage1_base_x
        else:
            if cfg.curr_base_x >= 0:
                base_x = cfg.curr_base_x
            elif cfg.curr_offset_from_target > 0:
                base_x = tgt[0] - cfg.curr_offset_from_target
            else:
                base_x = 0.0
        if cfg.curr_jitter_base_x > 0:
            base_x += rng.uniform(-cfg.curr_jitter_base_x,
                                  cfg.curr_jitter_base_x)
        bx, by, byaw = base_x, 0.0, 0.0
        if cfg.randomize:
            bx += rng.uniform(-cfg.rand_base_xy, cfg.rand_base_xy)
            by += rng.uniform(-cfg.rand_base_xy, cfg.rand_base_xy)
            byaw += rng.uniform(-cfg.rand_base_yaw, cfg.rand_base_yaw)
        qb = self.qadr["base_free"]
        self.data.qpos[qb:qb + 3] = [bx, by, 0.12]
        self.data.qpos[qb + 3:qb + 7] = [np.cos(byaw / 2), 0, 0,
                                         np.sin(byaw / 2)]

        # carry pose + preloaded grip
        for j, v in CARRY_POSE.items():
            self.data.qpos[self.qadr[j]] = v
        self.data.qpos[self.qadr["finger_left"]] = -0.016
        self.data.qpos[self.qadr["finger_right"]] = -0.016

        # ---- arm start curriculum ----
        # Start the arm part-way toward a placement-ready pose above the target
        # so the task is explorable; anneal toward the plain carry pose at the
        # final Level. curr_start_reach (>=0) overrides stage1_start_reach; for
        # stage2/3 the placement pose is computed relative to the CURRENT base.
        reach = cfg.curr_start_reach
        if reach < 0 and cfg.stage == "stage1":
            reach = cfg.stage1_start_reach
        if reach < 0:
            reach = 0.0
        if cfg.curr_jitter_reach > 0:
            reach = float(np.clip(
                reach + rng.uniform(-cfg.curr_jitter_reach,
                                    cfg.curr_jitter_reach), 0.0, 1.0))
        if reach > 0:
            mujoco.mj_forward(self.model, self.data)
            above = tgt.copy()
            above[2] = cfg.table_top_z + cfg.object_half_z + 0.06
            q_place = self._reset_ik(above)
            for k, j in enumerate(ARM_JOINTS):
                q0 = CARRY_POSE[j]
                self.data.qpos[self.qadr[j]] = (1 - reach) * q0 + \
                    reach * q_place[k]

        # optional target/table randomization
        if cfg.randomize and cfg.rand_target_xy > 0:
            t = np.array(cfg.place_target, float)
            t[0] += rng.uniform(-cfg.rand_target_xy, cfg.rand_target_xy)
            self.data.mocap_pos[self.mocap_target] = t
        elif cfg.curr_jitter_target_x > 0:
            t = np.array(cfg.place_target, float)
            t[0] += rng.uniform(-cfg.curr_jitter_target_x,
                                cfg.curr_jitter_target_x)
            self.data.mocap_pos[self.mocap_target] = t

        # place object at EE grasp center, settle a few steps with grip closing
        mujoco.mj_forward(self.model, self.data)
        ee = self._ee_pos()
        qo = self.qadr["object_free"]
        self.data.qpos[qo:qo + 3] = ee
        self.data.qpos[qo + 3:qo + 7] = [1, 0, 0, 0]
        mujoco.mj_forward(self.model, self.data)

        # init arm/grip targets
        # init arm/grip targets to the actual start pose (so the settle holds
        # it, including any Stage-1 curriculum offset) not the bare carry pose
        self._arm_target = np.array(
            [self.data.qpos[self.qadr[j]] for j in ARM_JOINTS])
        self._grip_target = GRIP_CLOSED
        self._wheel_l_cmd = 0.0
        self._wheel_r_cmd = 0.0
        self._set_ctrl(wheel_l=0.0, wheel_r=0.0)

        # settle the grasp physically (no artificial weld; just close + gravity)
        for _ in range(60):
            mujoco.mj_step(self.model, self.data)

        # episode state
        self._step = 0
        self._released = False
        self._placed = False
        self._place_rewarded = False
        self._goal_rewarded = False
        self._collided_steps = 0
        self._light_contact_steps = 0
        self._collision_ended = False
        self._in_place_interval = False
        self._place_interval_active = False
        self._min_speed_in_interval = np.inf
        self._stop_time_in_interval = 0.0
        self._settle_counter = 0
        self._post_place_fail = False
        self._gentle_release = False
        self._gentle_placed = False
        self._gentle_deferred = 0.0
        self._gentle_hold_counter = 0
        self._released_latched = False
        self._rsi_used = False
        self._place_time = None
        self._nonstop_ok = False
        self._task_min_speed = np.inf
        self._task_stop_time = 0.0
        self._speed_by_phase = {"pre": [], "place": [], "post": []}
        # event timeline + slide tracking (Sections 4.3-4.6)
        self._open_cmd_t = None
        self._contact_gone_t = None
        self._first_contact_t = None
        self._first_contact_xy = None
        self._open_cmd_xy = None
        self._detach_xy = None
        self._first_leg_contact_t = None
        self._detach_t = None
        self._settle_t = None
        self._settle_xy = None
        self._regrip_count_frames = 0
        self._max_disp = 0.0
        self._path_len = 0.0
        self._prev_xy = None
        self._prev_place_dist = self._obj_est_target_dist()
        self._prev_goal_dist = self._base_goal_dist()
        self._release_info = None
        self._last_grip_action = 0.0
        self._prev_height_gap = max(
            0.0, self._obj_est_pos()[2]
            - (cfg.table_top_z + cfg.object_half_z))
        self._traj = []  # for evaluation logging

        # ---- Reference State Initialization (optional) ----
        # With probability rsi_prob, overwrite the just-built start with a
        # scripted-reference mid-trajectory physical state so the policy can
        # explore the pre-contact / pre-release regime. The success latches
        # above stay False, so no past reward is granted (Section 5).
        if cfg.rsi_prob > 0 and self._rsi_pool:
            if rng.uniform() < cfg.rsi_prob:
                s = self._rsi_pool[rng.integers(len(self._rsi_pool))]
                self._restore_state(s)
                # small physically-safe jitter on arm targets (keeps grasp)
                if cfg.rsi_jitter > 0:
                    self._arm_target = self._arm_target + rng.uniform(
                        -cfg.rsi_jitter, cfg.rsi_jitter, size=4)
                self._set_ctrl(self._wheel_l_cmd, self._wheel_r_cmd)
                self._rsi_used = True

        return self._obs(), {}

    # ---------- control writing ----------
    def _set_ctrl(self, wheel_l, wheel_r):
        d = self.data
        # slew-limit wheel commands so torque is bounded (no instant lurch)
        max_dw = 1.2  # rad/s change per control step
        self._wheel_l_cmd += np.clip(wheel_l - self._wheel_l_cmd, -max_dw, max_dw)
        self._wheel_r_cmd += np.clip(wheel_r - self._wheel_r_cmd, -max_dw, max_dw)
        d.ctrl[self.aid["a_wheel_left"]] = self._wheel_l_cmd
        d.ctrl[self.aid["a_wheel_right"]] = self._wheel_r_cmd
        d.ctrl[self.aid["a_yaw"]] = self._arm_target[0]
        d.ctrl[self.aid["a_shoulder"]] = self._arm_target[1]
        d.ctrl[self.aid["a_elbow"]] = self._arm_target[2]
        d.ctrl[self.aid["a_wrist"]] = self._arm_target[3]
        d.ctrl[self.aid["a_grip"]] = self._grip_target

    # ---------- distances ----------
    def _obj_target_dist(self):
        return float(np.linalg.norm(self._obj_pos() - self._target()))

    def _obj_est_target_dist(self):
        """Estimated object->target distance (reward signal, no truth)."""
        return float(np.linalg.norm(self._obj_est_pos() - self._target()))

    def _ee_target_dist(self):
        return float(np.linalg.norm(self._ee_pos() - self._target()))

    def _base_goal_dist(self):
        bx, by, _ = self._base_pose()
        g = self._goal()
        return float(np.hypot(g[0] - bx, g[1] - by))

    # ---------- collision detection ----------
    def _check_collisions(self):
        """Classify robot collisions this substep by contact normal force.

        Returns (harmful, light):
          harmful - any admissible-geom-pair contact whose normal force exceeds
                    collision_force_thresh -> a real, unsafe collision.
          light   - a sub-threshold contact (a graze) -> physically tolerable
                    but still mildly discouraged.
        Allowed and ignored entirely: wheels/casters on the floor, fingers on
        the held object, object resting on the table."""
        harmful = False
        light = False
        for c in range(self.data.ncon):
            g1 = self.data.contact[c].geom1
            g2 = self.data.contact[c].geom2
            s = {g1, g2}
            r = s & self.robot_geoms
            if not r:
                continue
            other = (s - r)
            other = other.pop() if other else None
            # finger-object contact is the GRASP: allowed only while the object
            # is still held. After release, a finger touching the object is a
            # push on the placed object and is NOT exempt (Section 4.4). It is
            # classified by force like any other contact below.
            if (g1 in self.finger_geoms or g2 in self.finger_geoms) and \
               (other == self.gid_obj) and (not self._released):
                continue
            if other == self.gid_floor:
                continue
            if other in self.table_geoms or other == self.gid_obj:
                f = np.zeros(6)
                mujoco.mj_contactForce(self.model, self.data, c, f)
                if abs(f[0]) >= self.cfg.collision_force_thresh:
                    harmful = True
                else:
                    light = True
        return harmful, light

    # ---------- release / placement judging ----------
    def _object_on_table(self):
        o = self._obj_pos()
        cfg = self.cfg
        tgt = self._target()
        on_top = abs(o[2] - (cfg.table_top_z + cfg.object_half_z)) < cfg.place_z_tol
        xy = np.hypot(o[0] - tgt[0], o[1] - tgt[1]) < cfg.place_xy_tol
        # object actually supported by table (contact), not floating/thrown
        supported = False
        for c in range(self.data.ncon):
            s = {self.data.contact[c].geom1, self.data.contact[c].geom2}
            if self.gid_obj in s and (s & self.table_geoms):
                supported = True
        return on_top and xy and supported

    def _finger_object_contact(self):
        """True if either finger geom is currently contacting the object."""
        for c in range(self.data.ncon):
            s = {self.data.contact[c].geom1, self.data.contact[c].geom2}
            if self.gid_obj in s and (s & self.finger_geoms):
                return True
        return False

    def _finger_object_clearance(self):
        """Signed geometric gap (m) between the nearest finger inner face and
        the object, using current finger joint positions and object y-offset.
        Positive = a real gap (detached); ~0 or negative = touching/gripping.
        Fingers are symmetric slides along +/-y; the object half-width is in y.
        """
        fl = self.data.qpos[self.qadr["finger_left"]]
        fr = self.data.qpos[self.qadr["finger_right"]]
        # finger inner-face y in the palm frame: open pos +0.045, half-width
        # 0.006 -> inner face at (0.045 + joint) - 0.006 on the + side.
        inner_left = (0.045 + fl) - 0.006
        inner_right = (0.045 + fr) - 0.006    # mirror joint (axis -y)
        obj_half_w = float(self.model.geom_size[self.gid_obj][1])
        # object centre relative to the palm y is ~0; gap on each side:
        gap_l = inner_left - obj_half_w
        gap_r = inner_right - obj_half_w
        return float(min(gap_l, gap_r))

    def _gripper_clear(self):
        """True if the object is fully separated from both fingers: no current
        finger-object contact AND a positive geometric clearance (so a single
        contactless physics step with the fingers still around the object is
        not mistaken for detachment)."""
        if self._finger_object_contact():
            return False
        return self._finger_object_clearance() > self.cfg.release_gap

    def _object_on_table_contact(self):
        """True if the object currently contacts the TABLE TOP (not a leg)."""
        for c in range(self.data.ncon):
            g1, g2 = self.data.contact[c].geom1, self.data.contact[c].geom2
            s = {g1, g2}
            if self.gid_obj in s and (self.gid_table_top in s):
                return True
        return False

    def _object_table_contact_any(self):
        """Object touching any table geom (top or legs), with which geom."""
        on_top = on_leg = False
        for c in range(self.data.ncon):
            s = {self.data.contact[c].geom1, self.data.contact[c].geom2}
            if self.gid_obj in s:
                if self.gid_table_top in s:
                    on_top = True
                elif s & self.table_geoms:
                    on_leg = True
        return on_top, on_leg

    def _arm_object_push(self):
        """After release, detect an ARM-body (non-finger) or finger push on the
        placed object: returns (contact, total_normal_force). Fingers count
        here too (a finger pushing a released object is a push, not a grasp)."""
        force = 0.0
        touched = False
        armset = self.robot_geoms
        for c in range(self.data.ncon):
            g1, g2 = self.data.contact[c].geom1, self.data.contact[c].geom2
            s = {g1, g2}
            if self.gid_obj in s and (s & armset):
                touched = True
                f = np.zeros(6)
                mujoco.mj_contactForce(self.model, self.data, c, f)
                force += abs(float(f[0]))
        return touched, force

    def _update_tracking(self):
        """Per-control-step bookkeeping for release events and slide metrics
        (Sections 4.3-4.6). Updates only compact statistics; no full per-step
        log is stored here (that is done only in diagnostic mode)."""
        t = self._step / self.cfg.control_hz
        obj_xy = self._obj_pos()[:2].copy()
        on_top, on_leg = self._object_table_contact_any()

        # first table-TOP contact (may be before release)
        if on_top and self._first_contact_t is None:
            self._first_contact_t = t
            self._first_contact_xy = obj_xy.copy()
        if on_leg and self._first_leg_contact_t is None:
            self._first_leg_contact_t = t

        # gripper-open command event (first positive open action)
        if self._open_cmd_t is None and self._last_grip_action > 0.1:
            self._open_cmd_t = t
            self._open_cmd_xy = obj_xy.copy()
        # first contact-gone event (fingers no longer touching object)
        if self._contact_gone_t is None and self._released_latched is False \
                and not self._finger_object_contact() and self._open_cmd_t is not None:
            self._contact_gone_t = t
        # full detachment event = _released latched in the reward step
        # (recorded there); re-contact after detachment:
        if self._released and self._finger_object_contact():
            self._regrip_count_frames += 1

        # slide accumulators, measured from first table-top contact
        if self._first_contact_xy is not None:
            d = float(np.linalg.norm(obj_xy - self._first_contact_xy))
            self._max_disp = max(self._max_disp, d)
            if self._prev_xy is not None:
                self._path_len += float(np.linalg.norm(obj_xy - self._prev_xy))
        self._prev_xy = obj_xy

        # settle detection (object slow and on the table) for net-slide window
        obj_v = float(np.linalg.norm(self._obj_vel()))
        if (self._settle_t is None and on_top and obj_v < self.cfg.settle_speed
                and self._released):
            self._settle_t = t
            self._settle_xy = obj_xy.copy()

    def _obj_est_tilt_gap(self):
        """Estimated object tilt (deg) and bottom gap (m) from the EE pose and
        the KNOWN grasp geometry (object rigidly held at the EE orientation,
        centre ~ EE site). Realistic signal for shaped reward -- no object
        truth. The success JUDGE uses the true pose instead."""
        Ree = self.data.site_xmat[self.sid_ee].reshape(3, 3)
        tilt = float(np.degrees(np.arccos(np.clip(Ree[2, 2], -1, 1))))
        c = self._obj_est_pos()
        hx, hy, hz = self.model.geom_size[self.gid_obj]
        lowest = np.inf
        for sx in (-1, 1):
            for sy in (-1, 1):
                for sz in (-1, 1):
                    corner = c + Ree @ np.array([sx * hx, sy * hy, sz * hz])
                    lowest = min(lowest, corner[2])
        return tilt, float(lowest) - self.cfg.table_top_z

    # ---------- step ----------
    def step(self, action):
        cfg = self.cfg
        a = np.asarray(action, np.float32)
        i = 0
        # base command
        if self.use_base:
            v_cmd = float(a[0]) * 0.5          # target forward m/s scale
            w_cmd = float(a[1]) * 1.5          # target yaw rate scale
            i = 2
            wheel_l, wheel_r = self._diff_drive(v_cmd, w_cmd)
        elif cfg.stage == "stage2":
            wheel_l, wheel_r = self._const_speed_wheels(cfg.stage2_speed)
        else:  # stage1 fixed base
            wheel_l, wheel_r = 0.0, 0.0

        # arm command
        if cfg.arm_control == "workspace":
            dpos = a[i:i + 3] * cfg.ee_pos_step
            dpitch = float(a[i + 3]) * cfg.ee_pitch_step
            self._ik_step(dpos)
            # wrist pitch handled by IK's effect; add explicit pitch bias
            lo, hi = self.model.jnt_range[self.jid["j_wrist"]]
            self._arm_target[3] = np.clip(self._arm_target[3] + dpitch, lo, hi)
            i += 4
        else:  # joint
            dq = a[i:i + 4] * cfg.joint_step
            for k, j in enumerate(ARM_JOINTS):
                lo, hi = self.model.jnt_range[self.jid[j]]
                self._arm_target[k] = np.clip(self._arm_target[k] + dq[k],
                                              lo, hi)
            i += 4

        # gripper command (policy decides open/close timing)
        self._last_grip_action = float(a[i])
        self._grip_target = np.clip(
            self._grip_target + float(a[i]) * cfg.grip_rate,
            GRIP_CLOSED, GRIP_OPEN)

        self._set_ctrl(wheel_l, wheel_r)

        collided = False
        light_contact = False
        for _ in range(self.n_substeps):
            mujoco.mj_step(self.model, self.data)
            h, l = self._check_collisions()
            collided = collided or h
            light_contact = light_contact or l

        self._step += 1
        self._update_tracking()
        obs = self._obs()
        reward, info = self._reward(collided, light_contact)
        self._log_step(info)

        terminated = bool(info.get("terminated", False))
        truncated = self._step >= self.max_steps
        info["is_success"] = info.get("task_success", False)
        return obs, reward, terminated, truncated, info

    def _diff_drive(self, v, w):
        """Map (forward v, yaw rate w) to wheel angular velocities."""
        wheel_r_radius = 0.09
        half_track = 0.17
        wl = (v - w * half_track) / wheel_r_radius
        wr = (v + w * half_track) / wheel_r_radius
        mx = self.cfg.wheel_speed_max
        return float(np.clip(wl, -mx, mx)), float(np.clip(wr, -mx, mx))

    def _const_speed_wheels(self, speed):
        return self._diff_drive(speed, 0.0)

    # ---------- reward ----------
    def _reward(self, collided, light_contact=False):
        cfg = self.cfg
        r = 0.0
        info = {"terminated": False, "task_success": False,
                "place_success": False, "nonstop_success": False}
        comp = {}  # per-component accounting

        obj_true = self._obj_pos()          # truth: judging/eval only
        obj_est = self._obj_est_pos()        # estimate: reward only
        lin, ang = self._base_vel()
        base_speed = float(np.hypot(lin[0], lin[1]))
        ee_tgt_d = self._ee_target_dist()
        t_now = self._step / cfg.control_hz

        # ---- placement-interval non-stop tracking (fixed definition) ----
        if (not self._released) and ee_tgt_d < cfg.place_interval_radius:
            self._place_interval_active = True
        if self._place_interval_active and not self._released:
            self._min_speed_in_interval = min(self._min_speed_in_interval,
                                               base_speed)
            if base_speed < cfg.nonstop_min_speed:
                self._stop_time_in_interval += 1.0 / cfg.control_hz

        # ---- whole-task non-stop metrics (exclude fixed initial accel win) --
        if t_now >= cfg.accel_exclude_s:
            phase = ("post" if self._placed else
                     "place" if self._place_interval_active else "pre")
            self._speed_by_phase[phase].append(base_speed)
            self._task_min_speed = min(self._task_min_speed, base_speed)
            if base_speed < cfg.nonstop_min_speed:
                self._task_stop_time += 1.0 / cfg.control_hz

        # ---- collision: hard (harmful) vs soft (light graze) ----
        if collided:
            self._collided_steps += 1
            if cfg.collision_mode == "terminate":
                # one-time penalty + end the episode. w_collision (>= the worst
                # possible whole-episode time penalty) ensures crashing is never
                # a cheap way to escape the per-step time cost, so no extra
                # remaining-time term is needed (which would over-penalise and
                # scare the policy away from the table).
                if not self._collision_ended:
                    self._collision_ended = True
                    r -= cfg.w_collision
                    comp["collision"] = comp.get("collision", 0) \
                        - cfg.w_collision
                    info["terminated"] = True
            else:
                r -= cfg.w_collision
                comp["collision"] = comp.get("collision", 0) - cfg.w_collision
        elif light_contact:
            self._light_contact_steps += 1
            r -= cfg.w_collision_soft
            comp["contact_soft"] = (comp.get("contact_soft", 0)
                                    - cfg.w_collision_soft)

        # ---- drop penalty: object left the gripper AND fell, before placing.
        # Uses truth (an evaluation/failure signal, not shaped reward). ----
        rel_ee = obj_true - self._ee_pos()
        still_held = (np.linalg.norm(rel_ee[:2]) < 0.06 and abs(rel_ee[2]) < 0.08
                      and self._grip_width() < -0.015)
        dropped = (obj_true[2] < (cfg.table_top_z - 0.08) and not self._placed
                   and not still_held)
        if dropped and not self._placed:
            r -= cfg.w_drop
            comp["drop"] = -cfg.w_drop
            info["terminated"] = True

        # ---- place-approach shaping (ESTIMATED object -> target) ----
        # Only before placement, and only while the object is still held, so
        # the estimate (EE FK + grasp offset) is valid.
        if not self._placed and not self._released:
            d_est = self._obj_est_target_dist()
            prog = self._prev_place_dist - d_est
            r += cfg.w_place_progress * prog
            comp["place_prog"] = comp.get("place_prog", 0) + \
                cfg.w_place_progress * prog
            self._prev_place_dist = d_est
            # dense proximity bonus (bounded): smooth gradient pulling the EE /
            # held object toward the target, so the policy does not get stuck
            # idling. Uses the estimate (EE-based), not simulator truth.
            reach = cfg.w_reach * np.exp(-3.0 * d_est) / cfg.control_hz
            r += reach
            comp["reach"] = comp.get("reach", 0) + reach
            # low estimated object speed near target (discourage throwing)
            if ee_tgt_d < cfg.place_interval_radius:
                ospeed = float(np.linalg.norm(self._obj_est_vel()))
                sp = cfg.w_place_speed * (0.3 - min(ospeed, 0.3)) / 0.3
                r += sp / cfg.control_hz
                comp["place_speed"] = comp.get("place_speed", 0) + \
                    sp / cfg.control_hz
            # "place readiness" open bonus: reward OPENING the gripper only
            # when a release here would be good -- EE within the placement
            # radius, the held (estimated) object close to the rest height and
            # slow. Scales with how far the gripper is open, so the policy gets
            # a positive gradient for the open action in exactly the safe
            # configuration. Same gate as "not far / not high / not fast", so
            # it never pays for a release the bad_release penalty would punish.
            if cfg.w_place_ready_open > 0:
                ee_z = self._ee_pos()[2]
                rest_z = cfg.table_top_z + cfg.object_half_z
                low = ee_z < (rest_z + cfg.place_z_tol + 0.08)
                slow = float(np.linalg.norm(self._obj_est_vel())) < 0.4
                if ee_tgt_d < cfg.place_interval_radius and low and slow:
                    # Reward only genuine opening toward release: measured from
                    # just below the release latch (-0.005) up to fully open,
                    # so sitting half-closed earns nothing (no reward hack of
                    # parking half-open). The policy is paid only for committing
                    # to an actual release in this safe pose.
                    open_frac = np.clip(
                        (self._grip_width() - (-0.01))
                        / (GRIP_OPEN - (-0.01)), 0.0, 1.0)
                    pr = cfg.w_place_ready_open * open_frac / cfg.control_hz
                    r += pr
                    comp["place_ready_open"] = \
                        comp.get("place_ready_open", 0) + pr

            # ---- descent + open-action gradients (break the "hover closed"
            # local optimum: pull the object down to the rest height and give a
            # gradient to START opening, both gated to the safe region over the
            # target so they cannot farm or cause a bad release). ----
            est = self._obj_est_pos()
            xy_aligned = np.hypot(est[0] - self._target()[0],
                                  est[1] - self._target()[1]) < 0.08
            rest_z = cfg.table_top_z + cfg.object_half_z
            if xy_aligned:
                # potential-based descent toward rest height (no bobbing farm)
                gap = max(0.0, est[2] - rest_z)
                if cfg.w_descend > 0:
                    dprog = self._prev_height_gap - gap
                    r += cfg.w_descend * dprog
                    comp["descend"] = comp.get("descend", 0) + \
                        cfg.w_descend * dprog
                self._prev_height_gap = gap
                # action-level open gradient while aligned and not-high
                if cfg.w_open_action > 0 and est[2] < (rest_z + 0.10):
                    open_cmd = max(0.0, self._last_grip_action)
                    oa = cfg.w_open_action * open_cmd / cfg.control_hz
                    r += oa
                    comp["open_action"] = comp.get("open_action", 0) + oa
            else:
                self._prev_height_gap = max(0.0, est[2] - rest_z)

        # ---- upright shaping: keep the held object level during the approach
        # and descent (the identified failure is a TILTED release). Dense,
        # gated to near the target and before release, using the ESTIMATED tilt
        # from the EE pose (known grasp geometry) -- not object truth. Bounded
        # and smooth; it rewards being upright, so it cannot be farmed by
        # hovering (time penalty dominates a static hover). ----
        if cfg.w_upright > 0 and not self._placed and not self._released:
            if ee_tgt_d < cfg.vel_radius:
                est_tilt, _ = self._obj_est_tilt_gap()
                up = cfg.w_upright * q_tol(est_tilt, cfg.gentle_tilt_tol_deg)
                r += up / cfg.control_hz
                comp["upright"] = comp.get("upright", 0) + up / cfg.control_hz

        # ---- R2: near-target world horizontal-speed penalty (estimate only) --
        # Discourage carrying the object fast through the release point so the
        # policy learns to cancel the base velocity with the arm. Active only
        # near the target, before release, while the object is held. Uses the
        # ESTIMATED object world velocity (EE Jacobian), never truth. Horizontal
        # only, so it does not fight a controlled descent; it does not reward
        # hovering (a pure penalty, bounded below by 0 via the max()).
        if cfg.reward_mode in ("R2", "R3") and not self._placed \
                and not self._released:
            if ee_tgt_d < cfg.vel_radius:
                vxy = float(np.linalg.norm(self._obj_est_vel()[:2]))
                excess = max(0.0, vxy - cfg.vel_tol)
                pen = cfg.w_vel * excess * excess
                r -= pen / cfg.control_hz
                comp["vel_pen"] = comp.get("vel_pen", 0) - pen / cfg.control_hz

        # ---- release detection + release-quality classification ----
        grip_w = self._grip_width()
        opening = grip_w > -0.005
        if (not self._released) and opening and self._gripper_clear():
            self._released = True
            self._released_latched = True
            self._detach_t = t_now               # full-detachment event
            self._detach_xy = obj_true[:2].copy()
            ov = self._obj_vel()                 # truth: judging/eval only
            R = self.data.xmat[self.bid_obj].reshape(3, 3)
            tilt_deg = float(np.degrees(np.arccos(np.clip(R[2, 2], -1, 1))))
            # true lowest-corner height (accounts for tilt); gap>0 above table,
            # gap<0 is penetration.
            bottom_gap = self._obj_lowest_z() - cfg.table_top_z
            self._release_info = {
                "obj_pos": obj_true.copy(),
                "ee_target_dist": ee_tgt_d,
                "obj_speed": float(np.linalg.norm(ov)),
                "obj_vxy": float(np.hypot(ov[0], ov[1])),
                "obj_vz": float(abs(ov[2])),
                "obj_height": obj_true[2],
                "bottom_gap": float(bottom_gap),
                "tilt_deg": tilt_deg,
                "t": t_now,
            }
            # GENTLE release = low world horizontal AND vertical speed, object
            # close to the table, upright. Judged from truth (an evaluation
            # signal). This is what separates a set-down from a drop/throw.
            self._gentle_release = (
                self._release_info["obj_vxy"] <= cfg.gentle_vxy_tol and
                self._release_info["obj_vz"] <= cfg.gentle_vz_tol and
                bottom_gap <= cfg.gentle_bottom_gap_tol and
                tilt_deg <= cfg.gentle_tilt_tol_deg)
            # bad release judged from the ESTIMATE available at release time:
            # EE far from target / too high / object (EE) moving fast.
            far = ee_tgt_d > cfg.place_interval_radius
            high = self._ee_pos()[2] > (cfg.table_top_z + cfg.object_half_z +
                                        cfg.place_z_tol + 0.08)
            fast = float(np.linalg.norm(self._obj_est_vel())) > 0.4
            if far or high or fast:
                r -= cfg.w_bad_release
                comp["bad_release"] = -cfg.w_bad_release
            elif cfg.reward_mode == "R0":
                # legacy: loose positive bonus for any "not far/high/fast" open.
                r += cfg.w_good_release
                comp["good_release"] = cfg.w_good_release
            else:
                # R1/R2: the release reward is GRADED by release quality and
                # aligned with the gentle criteria (Section 7.2). Quality in
                # [0,1] (1 = within all gentle tolerances). Additionally, a
                # release that is clearly non-gentle (tipping / too fast) incurs
                # a one-time COST, so opening early while the object is tilting
                # or moving is net-negative, not merely low-reward -- this
                # directly discourages the "open early and let it tumble"
                # behaviour. Velocity terms use the estimate; gap/tilt use the
                # known grasp geometry (documented in README).
                ev = self._obj_est_vel()
                evxy = float(np.hypot(ev[0], ev[1]))
                evz = float(abs(ev[2]))

                def q(x, tol):
                    return float(np.clip(1.0 - max(0.0, x - tol) / tol, 0.0, 1.0))
                # estimated tilt/gap from EE pose + known grasp geometry (not
                # object truth) so the shaped reward stays implementable on real
                # hardware (Section 2.5).
                est_tilt, est_gap = self._obj_est_tilt_gap()
                quality = (q(evxy, cfg.gentle_vxy_tol) *
                           q(evz, cfg.gentle_vz_tol) *
                           q(max(0.0, est_gap), cfg.gentle_bottom_gap_tol) *
                           q(est_tilt, cfg.gentle_tilt_tol_deg))
                r += cfg.w_good_release * quality
                comp["good_release"] = cfg.w_good_release * quality
                # one-time non-gentle-release cost (how far over tolerance the
                # release is), scaled by w_release_tip. Zero when within gentle.
                over = (max(0.0, evxy - cfg.gentle_vxy_tol) / cfg.gentle_vxy_tol
                        + max(0.0, evz - cfg.gentle_vz_tol) / cfg.gentle_vz_tol
                        + max(0.0, est_tilt - cfg.gentle_tilt_tol_deg)
                        / cfg.gentle_tilt_tol_deg)
                if cfg.w_release_tip > 0 and over > 0:
                    cost = cfg.w_release_tip * over
                    r -= cost
                    comp["release_tip"] = comp.get("release_tip", 0) - cost

        # ---- placement success: all conditions must hold for N steps ----
        # net slide = object horizontal displacement since the FIRST table-top
        # contact (which _update_tracking records, even before release).
        if self._first_contact_xy is not None:
            net_slide = float(np.linalg.norm(
                self._obj_pos()[:2] - self._first_contact_xy))
        else:
            net_slide = 0.0

        # object orientation + angular velocity (truth; success judging)
        Rtru = self.data.xmat[self.bid_obj].reshape(3, 3)
        obj_tilt_now = float(np.degrees(np.arccos(np.clip(Rtru[2, 2], -1, 1))))
        obj_angvel_now = float(np.linalg.norm(self._obj_angvel()))
        upright_now = (obj_tilt_now <= cfg.gentle_tilt_tol_deg and
                       obj_angvel_now <= cfg.settle_angvel)

        settled_base = (self._released and self._object_on_table()
                        and self._gripper_clear()
                        and float(np.linalg.norm(self._obj_vel()))
                        < cfg.settle_speed)
        # R3 additionally requires the object to be UPRIGHT and not spinning, so
        # a tipped-over "placement" never counts (Section 3.1). R0/R1/R2 keep the
        # legacy condition for comparison.
        settled_now = settled_base and (upright_now if cfg.reward_mode == "R3"
                                        else True)
        if settled_now:
            self._settle_counter += 1
        else:
            self._settle_counter = 0
        if (not self._place_rewarded) and \
                self._settle_counter >= cfg.place_hold_steps:
            self._placed = True
            self._place_rewarded = True
            self._place_time = t_now
            self._nonstop_ok = (
                self._min_speed_in_interval >= cfg.nonstop_min_speed and
                self._stop_time_in_interval <= 0.0 and
                self._place_interval_active)
            # GENTLE placement = gentle release AND the object did not slide far
            # from its first table-top contact.
            self._gentle_placed = bool(
                getattr(self, "_gentle_release", False) and
                net_slide <= cfg.gentle_slide_tol)
            if cfg.reward_mode == "R0":
                # legacy: full placement bonus regardless of release quality,
                # plus the non-stop bonus if the interval was non-stop.
                r += cfg.w_place_success
                comp["place_success"] = cfg.w_place_success
                if self._nonstop_ok:
                    r += cfg.w_nonstop_bonus
                    comp["nonstop_bonus"] = cfg.w_nonstop_bonus
            else:
                # R1/R2: the big bonuses require a GENTLE placement; a
                # non-gentle (fast/dropped) placement gets only partial credit
                # and NO non-stop bonus, so a gentle place strictly out-scores
                # a fast drop.
                if self._gentle_placed:
                    # Pay only a fraction now; the remainder is deferred until
                    # the object STAYS gently placed (Section 2.4), so later
                    # slide/topple forfeits the deferred part.
                    now_frac = 1.0 - cfg.gentle_hold_frac
                    r += cfg.w_place_gentle * now_frac
                    comp["place_gentle"] = cfg.w_place_gentle * now_frac
                    self._gentle_deferred = cfg.w_place_gentle * cfg.gentle_hold_frac
                    if self._nonstop_ok:
                        r += cfg.w_nonstop_bonus
                        comp["nonstop_bonus"] = cfg.w_nonstop_bonus
                else:
                    r += cfg.w_place_partial
                    comp["place_partial"] = cfg.w_place_partial

        # ---- post-placement integrity: object must STAY gently placed ----
        if self._placed:
            off_target = np.hypot(obj_true[0] - self._target()[0],
                                  obj_true[1] - self._target()[1]) > \
                (cfg.place_xy_tol + 0.06)
            fell = self._obj_lowest_z() < (cfg.table_top_z - 0.02)
            R = self.data.xmat[self.bid_obj].reshape(3, 3)
            toppled = np.degrees(np.arccos(np.clip(R[2, 2], -1, 1))) > 45.0
            # net slide since settling (post-placement quality degradation)
            if self._settle_xy is not None:
                post_slide = float(np.linalg.norm(
                    self._obj_pos()[:2] - self._settle_xy))
            else:
                post_slide = 0.0
            if off_target or fell:
                self._post_place_fail = True
            # a later large slide / topple revokes the GENTLE flag (but the
            # one-time reward already paid is not clawed back; the success flag
            # reported at episode end reflects the final state).
            if (post_slide > cfg.gentle_slide_tol or toppled or
                    off_target or fell):
                self._gentle_placed = False

        # ---- deferred gentle payment (Section 2.4): pay the held-back part of
        # the gentle bonus only after the object has STAYED gently placed for
        # gentle_hold_steps beyond the initial settle. If gentleness is revoked
        # above, the deferred part is never paid.
        if (self._place_rewarded and self._gentle_deferred > 0 and
                self._gentle_placed):
            self._gentle_hold_counter += 1
            if self._gentle_hold_counter >= cfg.gentle_hold_steps:
                r += self._gentle_deferred
                comp["place_gentle_held"] = self._gentle_deferred
                self._gentle_deferred = 0.0
        elif not self._gentle_placed:
            self._gentle_hold_counter = 0

        # ---- goal progress: only AFTER placement (gated) ----
        if self._placed:
            d = self._base_goal_dist()
            prog = self._prev_goal_dist - d
            r += cfg.w_goal_progress * prog
            comp["goal_prog"] = comp.get("goal_prog", 0) + \
                cfg.w_goal_progress * prog
            self._prev_goal_dist = d
            if (not self._goal_rewarded) and d < cfg.goal_radius:
                self._goal_rewarded = True
                r += cfg.w_goal_success
                comp["goal_success"] = cfg.w_goal_success
                info["terminated"] = True
        else:
            self._prev_goal_dist = self._base_goal_dist()

        # ---- stop / time penalties ----
        if self.use_base:
            if base_speed < cfg.nonstop_min_speed and not self._goal_rewarded:
                r -= cfg.w_stop
                comp["stop"] = comp.get("stop", 0) - cfg.w_stop
        r -= cfg.w_time
        comp["time"] = comp.get("time", 0) - cfg.w_time

        # ---- success flags (distinct types per Section 3) ----
        place_ok = self._place_rewarded and not self._post_place_fail
        gentle_ok = place_ok and getattr(self, "_gentle_placed", False)
        goal_ok = self._goal_rewarded
        nonstop_ok = place_ok and getattr(self, "_nonstop_ok", False)
        gentle_nonstop_ok = gentle_ok and getattr(self, "_nonstop_ok", False)
        task_ok = bool(place_ok and goal_ok and self._collided_steps == 0)
        # upright placement = placed AND object currently upright & on table
        # (mode-independent so R0/R1/R2 and R3 are comparable on the same bar).
        upright_ok = bool(place_ok and self._object_on_table()
                          and obj_tilt_now <= cfg.gentle_tilt_tol_deg)
        info["legacy_placement_success"] = place_ok    # (1) position/settle
        info["upright_placement_success"] = upright_ok  # (1b) + upright
        info["placement_success"] = place_ok
        info["gentle_placement_success"] = gentle_ok   # (2) gentle placement
        info["nonstop_placement_success"] = nonstop_ok  # (3) non-stop place
        info["gentle_nonstop_success"] = gentle_nonstop_ok  # (4) gentle+nonstop
        info["whole_task_success"] = task_ok           # (5) +goal reached
        # backward-compatible aliases (used by existing eval/plots/logger)
        info["place_success"] = place_ok
        info["nonstop_success"] = nonstop_ok
        info["task_success"] = task_ok
        info["nonstop_task_success"] = bool(task_ok and nonstop_ok)
        info["post_place_fail"] = self._post_place_fail
        info["gentle_release"] = getattr(self, "_gentle_release", False)
        info["obj_tilt"] = obj_tilt_now
        info["reward_components"] = comp
        info["base_speed"] = base_speed
        info["min_speed_interval"] = (
            None if np.isinf(self._min_speed_in_interval)
            else self._min_speed_in_interval)
        # whole-task non-stop summary (filled meaningfully at episode end)
        info["task_min_speed"] = (None if np.isinf(self._task_min_speed)
                                  else self._task_min_speed)
        info["task_stop_time"] = self._task_stop_time
        info["whole_task_nonstop"] = bool(
            task_ok and self._task_stop_time <= 0.0)
        # release-quality metrics (for Section 10 recording)
        ri = self._release_info or {}
        info["release_vxy"] = ri.get("obj_vxy")
        info["release_vz"] = ri.get("obj_vz")
        info["release_bottom_gap"] = ri.get("bottom_gap")
        info["release_tilt_deg"] = ri.get("tilt_deg")
        # event timeline + slide diagnostics (Sections 4.3-4.5, 3.2)
        info["t_open_cmd"] = self._open_cmd_t
        info["t_contact_gone"] = self._contact_gone_t
        info["t_first_table_contact"] = self._first_contact_t
        info["t_detach"] = self._detach_t
        info["t_settle"] = self._settle_t
        info["regrip_frames"] = self._regrip_count_frames
        info["max_slide"] = (self._max_disp
                             if self._first_contact_xy is not None else None)
        info["path_slide"] = (self._path_len
                             if self._first_contact_xy is not None else None)
        if self._first_contact_xy is not None:
            info["net_slide"] = float(np.linalg.norm(
                self._obj_pos()[:2] - self._first_contact_xy))
        else:
            info["net_slide"] = None
        if self._settle_xy is not None:
            info["post_settle_slide"] = float(np.linalg.norm(
                self._obj_pos()[:2] - self._settle_xy))
        else:
            info["post_settle_slide"] = None
        # per-interval horizontal displacement (Section 2.3)
        fc = self._first_contact_xy
        oc = self._open_cmd_xy
        dt = self._detach_xy
        st = self._settle_xy
        cur = self._obj_pos()[:2]

        def disp(a, b):
            return (float(np.linalg.norm(np.asarray(b) - np.asarray(a)))
                    if a is not None and b is not None else None)
        info["disp_contact_to_open"] = disp(fc, oc)
        info["disp_open_to_detach"] = disp(oc, dt)
        info["disp_detach_to_settle"] = disp(dt, st)
        info["disp_settle_to_end"] = disp(st, cur)
        info["obj_angvel"] = float(np.linalg.norm(self._obj_angvel()))
        return r, info

    # ---------- evaluation logging ----------
    def _log_step(self, info):
        bx, by, byaw = self._base_pose()
        lin, _ = self._base_vel()
        obj = self._obj_pos()
        tgt = self._target()
        ov = self._obj_vel()
        on_top, on_leg = self._object_table_contact_any()
        self._traj.append({
            "t": self._step / self.cfg.control_hz,
            "base_xy": (bx, by),
            "base_speed": float(np.hypot(lin[0], lin[1])),
            "base_vx": float(lin[0]),            # forward component (no reverse)
            "ee": self._ee_pos().tolist(),
            "ee_speed": float(np.linalg.norm(self._ee_vel())),
            "grip_w": float(self._grip_width()),
            "obj": obj.tolist(),
            "obj_speed": float(np.linalg.norm(ov)),
            "obj_vxy": float(np.hypot(ov[0], ov[1])),
            "obj_vz": float(ov[2]),
            "obj_angvel": float(np.linalg.norm(self._obj_angvel())),
            "obj_contact_top": bool(on_top),
            "obj_contact_leg": bool(on_leg),
            "finger_obj_contact": bool(self._finger_object_contact()),
            "place_err": float(np.hypot(obj[0] - tgt[0], obj[1] - tgt[1])),
            "released": self._released,
            "placed": self._placed,
            "phase": ("post" if self._placed else
                      "place" if self._place_interval_active else "pre"),
        })

    # ---------- rendering ----------
    def _get_renderer(self, w=640, h=480):
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, h, w)
        return self._renderer

    def render(self, cam="track", w=640, h=480, hud=True):
        r = self._get_renderer(w, h)
        camera = mujoco.MjvCamera()
        bx, by, _ = self._base_pose()
        if cam == "top":
            camera.lookat[:] = [1.2, 0.3, 0.3]
            camera.distance = 3.8
            camera.azimuth = 90
            camera.elevation = -75
        else:  # tracking 3/4 view
            camera.lookat[:] = [bx + 0.4, by + 0.25, 0.35]
            camera.distance = 2.2
            camera.azimuth = 130
            camera.elevation = -22
        r.update_scene(self.data, camera)
        img = r.render()
        if hud:
            img = self._draw_hud(img)
        return img

    def _draw_hud(self, img):
        """Overlay the evaluation HUD required by Section 12 of the task."""
        from PIL import Image, ImageDraw
        lin, _ = self._base_vel()
        speed = float(np.hypot(lin[0], lin[1]))
        obj = self._obj_pos()
        tgt = self._target()
        perr = float(np.hypot(obj[0] - tgt[0], obj[1] - tgt[1]))
        t = self._step / self.cfg.control_hz
        nonstop_ok = (self._place_interval_active and
                      self._min_speed_in_interval >= self.cfg.nonstop_min_speed)
        lines = [
            f"t = {t:5.2f} s",
            f"base speed = {speed:4.2f} m/s",
            f"place err  = {perr:5.3f} m",
            f"placed: {'YES' if self._placed else 'no'}"
            f"   released: {'YES' if self._released else 'no'}",
            f"non-stop: {'OK' if nonstop_ok else '--'}"
            f"   goal: {'REACHED' if self._goal_rewarded else '--'}",
            f"target=({tgt[0]:.2f},{tgt[1]:.2f})  goal=({self._goal()[0]:.1f},"
            f"{self._goal()[1]:.1f})",
        ]
        im = Image.fromarray(img)
        d = ImageDraw.Draw(im)
        d.rectangle([0, 0, 250, 16 * len(lines) + 8], fill=(0, 0, 0))
        for i, ln in enumerate(lines):
            col = (120, 255, 120) if (self._placed or nonstop_ok) else \
                  (255, 255, 255)
            d.text((6, 4 + i * 16), ln, fill=col)
        return np.asarray(im)

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None


def make_env(cfg: Config, render_mode=None):
    return NonStopPlacementEnv(cfg, render_mode=render_mode)
