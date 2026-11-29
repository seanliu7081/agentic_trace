"""Short-horizon contact prediction for the privileged simulation demonstrator."""
from copy import copy, deepcopy
from itertools import product
from types import SimpleNamespace
from typing import NamedTuple

import mujoco
import numpy as np

from atrace.gcp import LeakyPLAI
from atrace.geometry import mat_to_rotvec, rotvec_to_mat
from .fast_sim import FastSimRobot


class TeacherQueryWorkspace:
    """An isolated simulation scratchpad for a worker's supervision-only queries."""
    def __init__(self):
        self.planner = None
        self.source_robot = None
        self.joint = None
        self.choice = None
        self.axial = None

    @staticmethod
    def locked(env):
        return (env.kind == "turn" and env.entry_ok and env.facts["firm"]
                and env.command_width < .04 and not (env.slip_lost and not env.regrasped)
                and env.fast_rb.last_substep_max_pen_m < .001)

    def remember(self, env, teacher, was_locked):
        """Carry only a load proposal across a physically observed bilateral step."""
        key = env.key, env.starts, env.steps, env.contract.target_rot_rad
        plan = teacher.teacher_rotary_mpc
        # The advanced solver can bridge short, physically observed one-pad
        # intervals. The label cannot assert a grasp that has disappeared.
        supported = (env.sensed_hold or env.facts["left_target"] or env.facts["right_target"])
        keep_plan = (plan is not None and supported and env.command_width < .04
                     and not (env.slip_lost and not env.regrasped))
        have_released = (plan is not None and plan.releasing and env.command_width >= .04 and
                         abs(env.contract.target_rot_rad - env.progress()[1]) <= env.contract.rot_tolerance)
        self.axial = key, teacher.teacher_axial_needed, deepcopy(plan) if keep_plan or have_released else None
        self.choice = key, None, -100, None
        if (was_locked and self.locked(env) and not teacher.teacher_release_pending
                and (teacher.teacher_load is not None or teacher.teacher_last_side_load is not None)):
            self.choice = key, teacher.teacher_load, teacher.teacher_load_step, teacher.teacher_last_side_load

    def prime_label(self, view):
        # A label cannot assert that an unexecuted grasp, brake or release occurred.
        # Keep the four-tick planning cadence only while real pad contact persists.
        if self.axial is not None:
            key, needed, plan = self.axial
            if key == (view.key, view.starts, view.steps, view.contract.target_rot_rad):
                view.teacher_axial_needed, view.teacher_rotary_mpc = needed, deepcopy(plan)
        if self.choice is not None:
            key, load, tick, side = self.choice
            if key == (view.key, view.starts, view.steps, view.contract.target_rot_rad):
                if not self.locked(view):
                    load, tick, side = None, -100, None
                view.teacher_load, view.teacher_load_step, view.teacher_last_side_load = load, tick, side

    def for_env(self, env):
        if self.source_robot is not env.fast_rb or self.joint != env.part.joint:
            self.planner = GripRollout(env)
            self.source_robot = env.fast_rb
            self.joint = env.part.joint
        return self.planner


class GripPrediction(NamedTuple):
    progress: float
    speed: float
    bilateral: float
    penetration: float
    slip: float
    shear: float
    gap: float

    def can_drive_lever(self):
        return self.bilateral >= .18 and self.penetration < .001 and self.progress > 0. and self.speed > 0.


class GripRollout:
    """Compare pad loads on an isolated integration state with the actual OSC."""

    seated_lever_load = (0., 0., .030, 1., 0., .022, 0., -.008, .023)

    def axial_stall(self, env):
        """Forecast the ordinary axial pinch and compare its travel to the deadline."""
        branch = env.teacher_query_view()
        # The physical prefix and the load candidate simulations require
        # independent integration states. Neither needs cameras or live RNG.
        prefix = GripRollout(env).robot
        prefix.set_penetration_pairs(env.pairs)
        mujoco.mj_getState(env.m, env.d, self.state, self.state_spec)
        mujoco.mj_setState(env.m, prefix.d, self.state, self.state_spec)
        mujoco.mj_forward(env.m, prefix.d)
        prefix._q_init[:] = env.fast_rb._q_init
        prefix._grip_cur[:] = env.fast_rb._grip_cur
        branch.fast_rb, branch.d, branch.turn_rollout = prefix, prefix.d, self
        branch.ss = copy(env.ss)
        branch.ss.robot = prefix.base
        branch.core = LeakyPLAI(env.core.R_des, env.core.p_des, env.core.retention)
        direction = np.sign(env.contract.target_rot_rad)
        target = abs(env.contract.target_rot_rad) - env.contract.rot_tolerance
        first_grip = None
        max_speed = 0.
        for _ in range(min(48, env.horizon - env.steps - 10)):
            rotation, position = prefix.eef_pose()
            action = branch._geometric_expert_action()
            rd, pd, alpha, branch.command_width = branch.core.command(action, rotation, position)
            branch.core.apply_gains(prefix, alpha)
            grip = np.clip((branch.command_width - 2*prefix._pad_off)/.04 - 1., -1., 1.)
            prefix._grip_cur[:] = grip, -grip
            prefix.step(rd, pd, 0.)
            branch.steps += 1
            branch.facts = branch._contacts()
            if branch.facts["firm"]:
                branch.grasp_latched = True
                if first_grip is None:
                    first_grip = branch.steps
            elif not (branch.facts["left_target"] or branch.facts["right_target"]):
                branch.grasp_latched = False
            branch.sensed_hold = branch.facts["firm"]
            if first_grip is not None:
                max_speed = max(max_speed, direction * prefix.d.qvel[self.dadr])
                if branch.steps - first_grip >= 12:
                    progress = direction * (prefix.d.qpos[self.qadr] - branch.initial_joint)
                    return progress + max_speed*(env.horizon - branch.steps - 10)*.05 < target
        return False

    def __init__(self, env):
        robot = env.fast_rb
        base = copy(robot.base)
        base.d = mujoco.MjData(robot.m)
        base.on_step = None
        base.ctrl = copy(base.ctrl)
        base.ctrl.initial_joint = robot._q_init.copy()
        base.ctrl.kp, base.ctrl.kd = robot._kp.copy(), robot._kd.copy()
        # FastSimRobot writes the grip command and controller registers. Both
        # belong to the trial, even when the model and actuator maps are shared.
        gripper = copy(base.robot.gripper)
        gripper.current_action = robot._grip_cur.copy()
        base.robot = SimpleNamespace(gripper=gripper,
                                     _ref_joint_actuator_indexes=base.robot._ref_joint_actuator_indexes)
        self.robot = FastSimRobot(base, robot.substeps, robot.split_step)
        self.state_spec = mujoco.mjtState.mjSTATE_INTEGRATION
        self.state = np.empty(mujoco.mj_stateSize(robot.m, self.state_spec))
        self.qadr, self.dadr = env.ss._adr(env.part.joint)

    def drive(self, env, robot, core, params):
        side, preload, compression, lead = params[:4]
        tangential = params[4] if len(params) > 4 else .020
        # Older demonstration snapshots store the tangent load without an arc.
        depth, arc = params[5:7] if len(params) > 5 else (0., 0.)
        rotation, _ = robot.eef_pose()
        data = robot.d
        angle = data.qpos[self.qadr] - env.initial_joint
        error = env.contract.target_rot_rad - angle
        contact = data.xpos[env.bid] + data.xmat[env.bid].reshape(3, 3) @ env.hint_local
        jaw = rotation[:, 0] - env.axis * (rotation[:, 0] @ env.axis)
        jaw /= max(1e-9, np.linalg.norm(jaw))
        tangent = np.sign(error) * np.cross(env.axis, -jaw)
        orbit = np.cross(env.axis, contact - env.anchor)
        load = side * (preload*jaw + tangential*tangent)
        yaw_lead = np.clip(error, -lead, lead)
        if arc:
            # Move the actual pad site, with its axial seating depth, on the
            # shaft's rigid arc. Zero side load is a symmetric pinch.
            site = contact + depth*rotation[:, 2] + load
            target = env.anchor + rotvec_to_mat(env.axis*np.clip(error, -arc, arc)) @ (site-env.anchor)
        elif len(params) == 9:
            # Seat against the narrow section closer to the pivot. Its longer
            # time under load is checked by the forecast before using this arc.
            reach = contact - env.anchor
            radial = reach - env.axis * (reach @ env.axis)
            radial /= max(1e-9, np.linalg.norm(radial))
            tangent = np.sign(error) * np.cross(env.axis, radial)
            target = contact + params[7]*radial + params[8]*tangent + depth*env.contact_R[:, 2]
            yaw_lead = lead*np.sign(error)
        else:
            target = contact + load + np.clip(error, -.18, .18)*orbit
        desired = rotvec_to_mat(env.axis*(angle + yaw_lead)) @ env.contact_R
        width = max(0., robot.finger_opening() - compression)
        return np.clip(np.r_[rotation.T @ (target - core.p_des)/.008,
                             rotation.T @ mat_to_rotvec(desired @ core.R_des.T)/np.deg2rad(4.5),
                             1., width/.04 - 1.], -1., 1.)

    @staticmethod
    def _prefer_active_side(old_side, best, same_side):
        if same_side is None:
            return False
        best_score, best_progress, best_load = best
        score, progress, _ = same_side
        return (best_load is not None and best_load[0] == -old_side
                and score >= best_score - .012 and progress >= best_progress - .012)

    def _forecast(self, env, nominal, params, angle, error, horizon, *, stop_at_goal=False):
        robot, data = self.robot, self.robot.d
        mujoco.mj_setState(env.m, data, self.state, self.state_spec)
        mujoco.mj_forward(env.m, data)
        robot._q_init[:] = env.fast_rb._q_init
        robot._grip_cur[:] = env.fast_rb._grip_cur
        core = LeakyPLAI(env.core.R_des, env.core.p_des, env.core.retention)
        initial_rotation, _ = robot.eef_pose()
        bilateral_steps = 0
        peak_slip = 0.
        penetration = 0.
        for tick in range(1, horizon + 1):
            action = nominal if params is None else self.drive(env, robot, core, params)
            rotation, tcp = robot.eef_pose()
            rd, pd, alpha, width = core.command(action, rotation, tcp)
            core.apply_gains(robot, alpha)
            grip = np.clip((width - 2*robot._pad_off)/.04 - 1., -1., 1.)
            robot._grip_cur[:] = grip, -grip
            robot.step(rd, pd, 0.)
            first, second = data.contact.geom[:data.ncon].T
            on_first, on_second = env.grasp_g[first], env.grasp_g[second]
            left = np.any((on_first & env.left_g[second]) | (on_second & env.left_g[first]))
            right = np.any((on_first & env.right_g[second]) | (on_second & env.right_g[first]))
            bilateral_steps += left and right
            wrist_travel = env.axis @ mat_to_rotvec(robot.eef_pose()[0] @ initial_rotation.T)
            shaft_travel = data.qpos[self.qadr] - env.initial_joint - angle
            peak_slip = max(peak_slip, abs(wrist_travel-shaft_travel))
            penetration = max(penetration, robot.last_substep_max_pen_m)
            if stop_at_goal:
                remaining = error - shaft_travel
                if abs(remaining) < .65 * env.contract.rot_tolerance or remaining * error < 0.:
                    break
        final = data.qpos[self.qadr] - env.initial_joint
        rotation, tcp = robot.eef_pose()
        shear = env.axis @ mat_to_rotvec(rotation @ env.contact_R.T) - final
        contact = data.xpos[env.bid] + data.xmat[env.bid].reshape(3, 3) @ env.hint_local
        gap = np.linalg.norm(tcp - contact)
        progress = abs(error) - abs(env.contract.target_rot_rad - final)
        speed = np.sign(error) * data.qvel[self.dadr]
        return GripPrediction(progress, speed, bilateral_steps/tick, penetration, peak_slip, shear, gap)

    def select(self, env, nominal, prev_load=None):
        robot = self.robot
        robot.set_penetration_pairs(env.pairs)
        mujoco.mj_getState(env.m, env.d, self.state, self.state_spec)
        angle = env.d.qpos[self.qadr] - env.initial_joint
        error = env.contract.target_rot_rad - angle
        radius = np.linalg.norm(np.cross(env.axis, env.p_contact() - env.anchor))
        lever = env.kind == "turn" and radius > .5*env.fast_rb.finger_opening() + .008
        forward_speed = np.sign(error) * env.d.qvel[self.dadr]
        # A moving lever can still be accelerating into the existing load.
        # Introduce the deeper grip only at a stall or after reversal.
        try_seating = lever and (env.teacher_load == self.seated_lever_load or forward_speed <= .02)
        seated = None
        if try_seating and env.teacher_load == self.seated_lever_load:
            seated = self._forecast(env, nominal, self.seated_lever_load, angle, error, 45, stop_at_goal=True)
            if seated.can_drive_lever():
                return self.seated_lever_load
        best = (-np.inf, 0., None)
        same_side = None
        old_side = prev_load[0] if prev_load is not None else 0.
        locked = (env.facts["firm"] and not (env.slip_lost and not env.regrasped))
        opposed = [(*params, .020, 0., 0.) for params in
                   product((1., -1.), (.006, .018), (.005, .016, .035), (.050, .11))]
        # Probe weaker, stronger and more nearly normal pad loading. Each
        # candidate is subject to the same command and penetration limits.
        oblique = [(side, preload, compression, .080, tangential, 0., 0.)
                   for side, compression, (preload, tangential) in
                   product((1., -1.), (.003, .010, .025), ((.012, .009), (.020, .032), (.026, .016)))]
        centered = [(0., 0., compression, lead, 0., depth, arc)
                    for compression, lead, depth, arc in
                    product((.008, .028), (.065, .16), (-.005, .005), (.18, .42))]
        loaded_arc = [(side, .008, .018, .11, .010, depth, .32)
                      for side, depth in product((1., -1.), (-.005, .006))]
        for params in (None, *opposed, *oblique, *centered, *loaded_arc):
            trial = self._forecast(env, nominal, params, angle, error, 12)
            # Prefer measured progress that keeps the opposed contact on the
            # part. Unproductive wrist rotation, contact loss and collisions cost.
            score = (trial.progress - .8*max(0., abs(trial.shear)-.057) - 5.*max(0., trial.gap-.017)
                     - 35.*max(0., trial.penetration-.001)
                     + .024*trial.bilateral - .75*max(0., trial.slip-.035))
            if score > best[0]:
                best = score, trial.progress, params
            if (locked and old_side and params is not None and params[0] == old_side
                    and trial.bilateral >= .5 and trial.slip < .055 and trial.penetration < .001
                    and trial.progress > 0. and (same_side is None or score > same_side[0])):
                same_side = score, trial.progress, params
        # A reversal for a sub-degree advantage costs the contact maintained by
        # the active pad. Unsafe, sliding, or unproductive candidates get no preference.
        selected = same_side[2] if self._prefer_active_side(old_side, best, same_side) else best[2]
        if not try_seating or seated is not None:
            return selected
        # An offset lever can need several ticks of seating before torque
        # reaches the shaft. Compare sustained travel against the short-window
        # winner from the identical plant state, up to the release window.
        seated = self._forecast(env, nominal, self.seated_lever_load, angle, error, 45, stop_at_goal=True)
        if not seated.can_drive_lever():
            return selected
        previous = self._forecast(env, nominal, selected, angle, error, 45, stop_at_goal=True)
        if seated.progress + .4*seated.speed > previous.progress + .4*max(0., previous.speed) + .02:
            return self.seated_lever_load
        return selected
