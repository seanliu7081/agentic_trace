"""Privileged action-space search for a stalled axial pinch in the simulator."""
from dataclasses import dataclass

import mujoco
import numpy as np

from atrace.gcp import LeakyPLAI
from atrace.geometry import mat_to_rotvec, rotvec_to_mat


def _lateral(env, rotation, position, anchor):
    rotation0, position0 = anchor
    twist = env.axis @ mat_to_rotvec(rotation @ rotation0.T)
    predicted = env.anchor + rotvec_to_mat(twist * env.axis) @ (position0 - env.anchor)
    displacement = position - predicted
    return displacement - env.axis * (env.axis @ displacement), twist


def _protect(env, command, rotation, position, gap, anchor):
    if anchor is None:
        return command
    action = command.copy()
    radial, _ = _lateral(env, rotation, position, anchor)
    distance = np.linalg.norm(radial)
    # Leave 4 mm of braking distance before the calibrated 12 mm slip tube.
    if distance > .008:
        correction = rotation.T @ (radial / distance) * min(1.5, (distance - .008) / .004)
        action[:3] = np.clip(action[:3] - correction, -1., 1.)
    action[7] = min(action[7], max(0., gap - .005) / .04 - 1.)
    return action


def _advance(robot, core, action, rotation, position):
    desired_rotation, desired_position, alpha, width = core.command(action, rotation, position)
    core.apply_gains(robot, alpha)
    grip = np.clip((width - 2 * robot._pad_off) / .04 - 1., -1., 1.)
    robot._grip_cur[:] = grip, -grip
    robot.step(desired_rotation, desired_position, 0.)


def _both_fingers(env, data):
    first, second = data.contact.geom[:data.ncon].T
    a, b = env.grasp_g[first], env.grasp_g[second]
    left = np.any((a & env.left_g[second]) | (b & env.left_g[first]))
    right = np.any((a & env.right_g[second]) | (b & env.right_g[first]))
    return bool(left and right)


@dataclass
class RotaryMPC:
    """Episode-local teacher state. The simulator scratchpad is supplied per query."""

    grip_rotation: np.ndarray
    grip_position: np.ndarray
    grip_angle: float
    proposal: np.ndarray
    rng: np.random.Generator
    last_search: int = -100
    releasing: bool = False

    @classmethod
    def acquire(cls, env):
        rotation, position = env.fast_rb.eef_pose()
        # Start the sampler with a side load, a tangent load and an axial
        # twist. Each component is an action fraction and competes in simulation.
        sign = np.sign(env.contract.target_rot_rad)
        twist_axis = rotation.T @ env.axis
        dominant = int(np.argmax(np.abs(twist_axis)))
        proposal = np.array([-.55, -.35 * sign, 0., 0., 0., 0., 1., -.7])
        proposal[3 + dominant] = .85 * np.sign(twist_axis[dominant]) * sign
        return cls(rotation.copy(), position.copy(), env.progress()[1], proposal,
                   np.random.default_rng(11))

    @staticmethod
    def preshape(env, action):
        """Rotate an open approach about its shaft before the jaws seat."""
        rotation, _ = env.fast_rb.eef_pose()
        desired = rotvec_to_mat(.75 * np.sign(env.contract.target_rot_rad) * env.axis) @ env.contact_R
        action = action.copy()
        action[3:6] = np.clip(rotation.T @ mat_to_rotvec(desired @ env.core.R_des.T)
                              / np.deg2rad(4.5), -1., 1.)
        return action

    def _score(self, env, planner, command, current, anchor):
        robot = planner.robot
        data = robot.d
        mujoco.mj_setState(env.m, data, planner.state, planner.state_spec)
        mujoco.mj_forward(env.m, data)
        robot._q_init[:] = env.fast_rb._q_init
        robot._grip_cur[:] = env.fast_rb._grip_cur
        core = LeakyPLAI(env.core.R_des, env.core.p_des, env.core.retention)
        goal = env.contract.target_rot_rad
        direction = np.sign(goal - current)
        # During loading the width can settle before torque builds. Once
        # underway, evaluate independent retention against the measured grasp.
        loaded = current * np.sign(goal) > .19 * abs(goal)
        registered = env.sensed_hold and anchor is not None
        previous_gap = env.fast_rb.finger_opening()
        estimated = env.tracker.progress_value
        detached = False
        peak = slip = shift = uncertainty = 0.
        opposed = 0
        rotation, position = robot.eef_pose()
        for _ in range(8):
            action = _protect(env, command, rotation, position, robot.finger_opening(), anchor)
            _advance(robot, core, action, rotation, position)
            peak = max(peak, robot.last_substep_max_pen_m)
            rotation, position = robot.eef_pose()
            angle = data.qpos[planner.qadr] - env.initial_joint
            radial, twist = _lateral(env, rotation, position, (self.grip_rotation, self.grip_position))
            shift = max(shift, np.linalg.norm(radial))
            slip = max(slip, abs(twist - (angle - self.grip_angle)))
            opposed += _both_fingers(env, data)
            if loaded:
                if registered and not detached:
                    radial, _ = _lateral(env, rotation, position, anchor)
                    gap = robot.finger_opening()
                    # Reserve clearance for the requested aperture even when
                    # the live pad correction tightens that command.
                    width = .04 * (command[7] + 1.)
                    detached = (np.linalg.norm(radial) > .0119 or gap - width < .0026 or
                                abs(gap - previous_gap) > .00445 or
                                gap < .95 * getattr(env.grip_observer, "rigid_grasp_gap", 0.) - .004)
                    if not detached:
                        delta = mat_to_rotvec(rotation @ env.tracker.grip_R0.T)
                        estimated = env.tracker.grip_val0 + env.axis @ delta
                    previous_gap = gap
                uncertainty = max(uncertainty, abs(estimated - angle))
        contact = data.xpos[env.bid] + data.xmat[env.bid].reshape(3, 3) @ env.hint_local
        progress = abs(goal - current) - abs(goal - angle)
        score = (progress + .27 * direction * data.qvel[planner.dadr]
                 - .7 * max(0., np.linalg.norm(position - contact) - .035)
                 - 60. * max(0., peak - .00085)
                 + .001 * (opposed / 8. - 1.) - .032 * max(0., slip - .28)
                 - 15. * max(0., shift - .012))
        if loaded:
            if detached and abs(goal - current) > .30:
                score -= .45
            score -= .65 * max(0., uncertainty - .32)
        return score

    def _choose(self, env, planner, current, anchor):
        planner.robot.set_penetration_pairs(env.pairs)
        mujoco.mj_getState(env.m, env.d, planner.state, planner.state_spec)
        count = 84
        candidates = self.rng.uniform(-1., 1., (count, 8))
        candidates[:, 6] = 1.
        candidates[:count//2] = np.clip(self.proposal + self.rng.normal(0., .28, (count//2, 8)), -1., 1.)
        candidates[:5] = self.proposal
        candidates[:, 7] = self.rng.uniform(-1., -.3, count)
        candidates[:count//3, 7] = -1.
        candidates[:3] = self.proposal
        candidates[:3, 7] = [-1., -.74, -.5]
        scores = [self._score(env, planner, a, current, anchor) for a in candidates]
        index = int(np.argmax(scores))
        best, score = candidates[index], scores[index]
        # A separate deterministic stream refines the winning load without
        # consuming observation noise, layout randomness or the next broad search.
        local = np.random.default_rng(3107 + env.steps)
        neighbours = np.clip(best + local.normal(0., .16, (16, 8)), -1., 1.)
        neighbours[:, 7] = np.minimum(neighbours[:, 7], -.3)
        for candidate in neighbours:
            value = self._score(env, planner, candidate, current, anchor)
            if value > score:
                best, score = candidate, value
        return best.copy()

    def action(self, env, planner):
        rotation, position = env.fast_rb.eef_pose()
        anchor = getattr(env.tracker, "grip_manifold", None)
        if not self.releasing and env.steps - self.last_search >= 3:
            current = env.d.qpos[planner.qadr] - env.initial_joint
            goal = env.contract.target_rot_rad
            if np.sign(goal) * (goal - current) <= .98 * env.contract.rot_tolerance:
                self.releasing = True
            else:
                self.proposal = self._choose(env, planner, current, anchor)
            self.last_search = env.steps
        if self.releasing:
            target = env.p_contact() - env.approach * .05
            step = np.clip(rotation.T @ (target - env.core.p_des) / .008, -1., 1.)
            return np.r_[step, 0., 0., 0., 1., 1.]
        return _protect(env, self.proposal, rotation, position, env.fast_rb.finger_opening(), anchor)
