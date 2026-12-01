"""Encoder-driven contact segments. All distances internal to the controller are meters."""
from collections import deque

import numpy as np
from scipy.spatial import cKDTree

from . import manip
from .sim_iface import HEAD_CAMERA, WRIST_CAMERA
from .ucs_r1_placement import ArmStrokeCheck


def _guard(h):
    h._portal_clearance = {}
    if not hasattr(h, "_portal_arm_guard"):
        h._portal_arm_guard = ArmStrokeCheck(h)
    guard = h._portal_arm_guard
    guard.held = (h.held,) if h.held is not None else ()
    q = h.rb.q()
    lim = h.rm.limits[:7]
    if np.any(np.minimum(q[:7] - lim[:, 0], lim[:, 1] - q[:7]) < 0.01):
        return "joint_limit"
    finger = 0.5 * (q[7] - q[8])
    if not guard(q[:7], finger, 0, 0):
        why = next(k for k, count in guard.rejected.items() if count)
        guard.rejected[why] = 0
        if why in ("table", "arm"):
            arm = h.rm.points_world(q[None], groups=[0])[0]
            if why == "table":
                clearance = np.min(arm[:, 2] - h.table_z - .5 * guard.pr)
            else:
                clearance = np.min(h.checker.point_clearance(arm, guard.held, unknown=False) - guard.pr)
            h._portal_clearance = dict(observed_arm_clearance_mm=round(1000 * clearance, 1),
                                       required_mm=12 if why == "table" else 8)
        return why + "_collision"
    return None


def _gap(h):
    return float(h.rb.finger_opening())


def check_grip(h):
    floor = getattr(h, "portal_gap_floor", None)
    if floor is None:
        floor = h.held_width if h.held is not None else None
    if floor is not None:
        gap = _gap(h)
        if gap < 0.002:
            h.portal_gap_floor = None
            return "grip_lost"
        if gap - floor >= 0.006:
            return "gap_rise"
        h.portal_gap_floor = min(floor, gap)
    return None


def move(h, op, delta_world_m):
    """Trace a measured arc length along a freely bending tangent, with zero lateral spring."""
    if op not in ("travel", "touch"):
        raise ValueError(op)
    rb = h.rb
    delta = np.asarray(delta_world_m, float)
    span = float(np.linalg.norm(delta))
    if delta.shape != (3,) or not np.isfinite(span) or span < 0.0001:
        raise ValueError("contact requires a finite nonzero displacement")
    direction = delta / span
    rotation, pos = rb.eef_pose()
    anchor = pos.copy()
    progress = 0.0
    history = deque([0.0], maxlen=13)  # 12 completed control steps between endpoints
    kp, kd = rb.ctrl.kp.copy(), rb.ctrl.kd.copy()
    stop = _guard(h) or check_grip(h)
    start = rb.steps
    try:
        rb.ctrl.kp[:] = [45., 45., 45., 10., 10., 10.]
        rb.ctrl.kd[:] = 2 * np.sqrt(rb.ctrl.kp)
        while stop is None:
            # Keep the spring loaded against static friction until measured arrival.
            rb.step(rotation, pos + 0.0045 * direction, grip=0.)
            rotation, measured = rb.eef_pose()
            progress += float((measured - pos) @ direction)
            pos = measured
            history.append(progress)
            stop = _guard(h) or check_grip(h)
            if stop:
                break
            if span - progress <= min(0.0008, 0.05 * span):
                stop = "reached"
            elif len(history) == 13 and history[-1] - history[0] < 0.0008:
                stop = "stall" if op == "touch" else "stalled_early"
            tangent = pos - anchor
            norm = np.linalg.norm(tangent)
            if norm > 0.002 and tangent @ direction > 0:
                direction = 0.8 * direction + 0.2 * tangent / norm
                direction /= np.linalg.norm(direction)
                anchor = pos.copy()
            if rb.steps % 4 == 0:
                h.swept.append(rb.q()[:7])
    finally:
        rb.ctrl.kp[:], rb.ctrl.kd[:] = kp, kd
        rb.last_goal = rb.eef_pose()
    return dict(ok=stop in ("reached", "stall"), stop=stop, requested_cm=round(100 * span, 2),
                actual_cm=round(100 * progress, 2), gap_mm=round(1000 * _gap(h), 2), steps=rb.steps - start,
                **h._portal_clearance)


def _open_width(h, gap, holding):
    """Measure outward clearance along each actual finger surface in the jaw frame."""
    R, p = h.rb.eef_pose()
    target = min(manip.MAX_GAP, gap + 0.014) if holding else manip.MAX_GAP
    clouds = []
    for camera in (HEAD_CAMERA, WRIST_CAMERA):
        frame = h.capture(camera)
        mask = ~frame.robot_mask & ~frame.meta.get("held_mask", np.zeros_like(frame.robot_mask))
        world, _ = frame.backproject(mask=mask, stride=2)
        local = (world - p) @ R
        band = ((abs(local[:, 1]) <= manip.FINGER_Y + 0.002) & (local[:, 2] >= manip.FINGER_ROOT_Z - 0.002)
                & (local[:, 2] <= manip.TIP_Z + 0.002) & (abs(local[:, 0]) < target / 2 + manip.FINGER_T + .003))
        clouds.append(local[band])
    cloud = np.concatenate(clouds)
    fingers = (h.rm.points_world(h.rb.q()[None], groups=[2])[0] - p) @ R
    for sign in (-1, 1):
        pad = fingers[sign * fingers[:, 0] > 0.]
        outer = sign * pad[:, 0]
        observed = cloud[sign * cloud[:, 0] > gap / 2]
        nearby = cKDTree(pad[:, 1:]).query_ball_point(observed[:, 1:], 0.004)
        clearances = [sign * point[0] - outer[indices].max() for point, indices in zip(observed, nearby) if indices]
        ahead = [d for d in clearances if d >= -0.001]
        if ahead:
            target = min(target, gap + 2 * max(0., min(ahead) - 0.001))
    return target


def gripper(h, action):
    """Hold a fixed hand pose while slewing the Panda's internal finger-position reference."""
    if action not in ("open", "close"):
        raise ValueError(action)
    rb = h.rb
    R, p = rb.eef_pose()
    start_gap = _gap(h)
    holding = getattr(h, "portal_gap_floor", None) is not None or h.held is not None
    opening = action == "open"
    target = _open_width(h, start_gap, holding) if opening else 0.
    target_joint = np.clip(0.5 * target - manip.PAD_OFFSET, 0., manip.MAX_JOINT) if opening else 0.
    servo = rb.robot.gripper
    joint_range = h.rm.limits[7, 1]
    reference = (float(servo.current_action[0]) + 1.) * 0.5 * joint_range
    history = deque(maxlen=5)
    stop = _guard(h)
    start = rb.steps
    while stop is None and rb.steps - start < 55:
        reference += np.clip(target_joint - reference, -0.0025, 0.0025)
        normalized = 2 * reference / joint_range - 1.
        servo.current_action = np.array([normalized, -normalized])
        rb.step(R, p, grip=0.)
        history.append(_gap(h))
        stop = _guard(h)
        if not stop and abs(reference - target_joint) < 1e-6 and len(history) == 5 and np.ptp(history) < 0.0004:
            if opening:
                # Unload the closing preload even if side clearance is zero; a
                # measured, stable increase must confirm release before the queue continues.
                minimum = max(target - 0.003, start_gap + 0.001 if holding else 0.)
                stop = "release_blocked" if history[-1] < minimum else "opened"
            else:
                stop = "grasp_empty" if history[-1] < 0.002 else "closed"
    if stop == "closed":
        h.portal_gap_floor = _gap(h)
    elif stop in ("opened", "grasp_empty"):
        h.portal_gap_floor = None
    return dict(ok=stop in ("opened", "closed"), stop=stop or "gap_unstable", gap_mm=round(1000 * _gap(h), 2),
                initial_gap_mm=round(1000 * start_gap, 2), target_gap_mm=round(1000 * target, 2),
                steps=rb.steps - start, **h._portal_clearance)
