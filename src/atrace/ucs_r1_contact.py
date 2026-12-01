"""Physical contact and two-view checkpoints for the UCS base controller in ucs_r1."""

from collections import deque
import json
import time

import numpy as np

from . import manip
from .geometry import mat_to_rotvec
from .llm import AstraError, text_part
from .sim_iface import HEAD_CAMERA, WRIST_CAMERA
from .ucs import LeakyPLAICompliantController, _unit
from .ucs_skill import EXEC_CFG, ExecGoal, UCSExecSkill, neutral_exec_action


ENTRIES = ["from_above", "from_camera_side", "from_image_left", "from_image_right", "down_then_in"]
RECOVERY_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "properties": {
        "action": {"type": "string", "enum": ["offset", "change_entry"]},
        "entry": {"type": "string", "enum": ENTRIES},
        "back_mm": {"type": "number"}, "right_mm": {"type": "number"},
        "up_mm": {"type": "number"}, "away_from_camera_mm": {"type": "number"},
        "evidence": {"type": "string"},
    },
    "required": ["action", "entry", "back_mm", "right_mm", "up_mm", "away_from_camera_mm", "evidence"],
}
STATE_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "properties": {"done": {"type": "boolean"}, "evidence": {"type": "string"}},
    "required": ["done", "evidence"],
}
STALL_WINDOW = 12
STALL_MIN_M = 0.0008
GAP_RISE_MM = 6.0


def _s1(h, kind, instructions, evidence, schema):
    head, wrist = h.capture(HEAD_CAMERA), h.capture(WRIST_CAMERA)
    h.save_img(kind + "_head", head.rgb)
    h.save_img(kind + "_wrist", wrist.rgb)
    content = h.task_parts() + [text_part(json.dumps(evidence))] + h.head_and_wrist_content(head, wrist)
    start = time.time()
    try:
        data, record = h.astra.call(kind, instructions, content, schema)
    finally:
        h._tick("model_wait", start)
    h.log(kind, answer=data, record=record, measured=evidence)
    return data


def articulation_look(h, part, want, stroke, state):
    evidence = {"part": part.name, "requested_state": want, "depth_reading": h._state_words(state),
                "stroke_stop": stroke["stop"], "travel_mm": round(1000 * stroke["travel"], 1)}
    try:
        return _s1(h, "r1_articulation_look",
                   "Inspect the part and its surrounding fixture in both images. Decide whether its requested "
                   "physical end state is visible now. For closed, look for a flush front and a shut opening. "
                   "For open, look for the exposed opening and displaced front. Return done=false if uncertain. "
                   "Explain what you see in one sentence.", evidence, STATE_SCHEMA)
    except AstraError as e:
        h.log("r1_articulation_look_error", error=str(e))
        return {"done": False, "evidence": str(e)}


def _gap_check(h, floor_mm, phase):
    from .harness import StageFailure

    gap_mm = 1000 * h.rb.finger_opening()
    if phase == "placement" and gap_mm < 2.0:
        h.rb.step(*h.rb.eef_pose(), grip=0.0)
        h.log("r1_payload_lost", gap_mm=round(gap_mm, 1), phase=phase)
        raise StageFailure("dropped_in_transit", phase=phase, gap_mm=round(gap_mm, 1))
    if gap_mm - floor_mm >= GAP_RISE_MM:
        h.rb.step(*h.rb.eef_pose(), grip=0.0)
        evidence = {"phase": phase, "minimum_gap_mm": round(floor_mm, 1), "gap_mm": round(gap_mm, 1),
                    "rise_mm": round(gap_mm - floor_mm, 1)}
        h.log("r1_gap_rise", **evidence)
        raise StageFailure("maintained_grip_gap_changed", **evidence)
    floor_mm = min(floor_mm, gap_mm)
    if phase == "placement":
        h._r1_gap_floor = floor_mm / 1000.
    return floor_mm


def _stalled(errors):
    return len(errors) == STALL_WINDOW and errors[0] - min(errors) < STALL_MIN_M


def run_mechanism(h, goal, w_free, guard=None, max_steps=None, checkpoint=None):
    """Run the neutral screw guide until a measured motion, stall or load event."""
    skill = UCSExecSkill(h.rm.limits[:7])
    history = deque(maxlen=STALL_WINDOW)
    rotate = goal.mode == "knob_turn"
    p0 = h.rb.eef_pose()[1]
    far = p0.copy()
    progress_m = 0.0
    next_checkpoint = 0.115
    gap_floor = 1000 * h.rb.finger_opening()
    cmd = neutral_exec_action()
    alpha = EXEC_CFG["alpha_lo"] + (cmd[6] + 1.0) * 0.5 * (EXEC_CFG["alpha_hi"] - EXEC_CFG["alpha_lo"])
    try:
        skill.start(h.rb, goal, max_steps=max_steps, tare_wrench=w_free)
        cap = skill.plai.cfg["f_steady_cap"] * (0.5 + 0.5 * alpha)
        while True:
            prev = skill.p.copy()
            tangent = skill.screw_tracker.tangent.copy()
            skill.step(cmd)
            progress_m += float((skill.p - prev) @ tangent)
            if goal.mode != "push_close":
                gap_floor = _gap_check(h, gap_floor, goal.mode)
            if float((skill.p - p0) @ goal.believed_tangent) > float((far - p0) @ goal.believed_tangent):
                far = skill.p.copy()
            if skill.k % 4 == 0:
                h.swept.append(h.rb.q()[:7])
            force = float(np.linalg.norm(h.rb.wrench()[0] - skill.plai.w0[:3]))
            progress = skill.rot_accum if rotate else progress_m
            history.append((goal.target_span - progress) * (0.05 if rotate else 1.0))
            if goal.mode != "push_close" and h.rb.finger_opening() < 0.002:
                stop = "missed_part"
            elif force >= cap or skill.stop == "force":
                stop = "force_limit"
            elif guard is not None and guard(h.rb.q()) is not None:
                stop = "guard"
            elif skill.screw_tracker.endstop_count >= skill.screw_tracker.cfg["endstop_steps"] or _stalled(history):
                stop = "stalled"
            elif progress >= goal.target_span:
                stop = "reached_span"
            elif skill.stop:
                stop = skill.stop
            else:
                if checkpoint is not None and progress_m >= next_checkpoint:
                    checkpoint(skill.p - p0, progress_m, skill.screw_tracker.tangent)
                    # Relay from the encoder pose, holding the same part and retaining both the wrench
                    # baseline and the online tangent for the next section of a swinging door.
                    skill.plai.reset_state(skill.R, skill.p, skill.plai.w0)
                    history.clear()
                    next_checkpoint = progress_m + 0.115
                continue
            return {"stop": stop, "steps": skill.k, "disp": far - p0, "rotation_rad": float(skill.rot_accum),
                    "force_n": round(force, 2), "gap_mm": round(1000 * h.rb.finger_opening(), 1)}
    finally:
        LeakyPLAICompliantController.restore_nominal_gains(h.rb)


def _line(h, plai, rotation, goal, gap_floor, grip=0.0, unloading=False):
    """Follow one contact segment at 20 Hz, retaining the original wrench tare across bends."""
    rb = h.rb
    R, p = rb.eef_pose()
    plai.reset_state(R, p, plai.w0)
    v = np.zeros(3)
    errors = deque(maxlen=STALL_WINDOW)
    n_max = 40 + int(np.ceil(np.linalg.norm(goal - p) / 0.0015))
    cap = plai.cfg["f_steady_cap"] * (0.5 + 0.5 * 0.85)
    for k in range(n_max):
        err = goal - p
        distance = float(np.linalg.norm(err))
        force = float(np.linalg.norm(rb.wrench()[0] - plai.w0[:3]))
        rot_err = mat_to_rotvec(rotation @ R.T)
        if distance < 0.004 and np.linalg.norm(rot_err) < 0.10:
            stop = "pose_arrived"
            break
        if (force >= cap and not (unloading and k < 5)) or _stalled(errors):
            stop = "force_limit" if force >= cap else "segment_stall"
            break
        previous = p
        step = err * min(1.0, 0.005 / max(distance, 1e-6))
        R_cmd, p_cmd, _ = plai.compute_command(step, 0.35 * rot_err, 0.85, R, p, v, np.hstack(rb.wrench()))
        rb.step(R_cmd, p_cmd, grip=grip)
        R, p = rb.eef_pose()
        v = (p - previous) / EXEC_CFG["dt"]
        if gap_floor is not None:
            gap_floor = _gap_check(h, gap_floor, "placement")
            h.ucs_store.update_held(R, p)
        if k % 4 == 0:
            h.swept.append(rb.q()[:7])
        errors.append(np.linalg.norm(goal - p) + 0.05 * np.linalg.norm(mat_to_rotvec(rotation @ R.T)))
    else:
        stop = "time"
    rb.step(*rb.eef_pose(), grip=grip)
    if gap_floor is not None:
        gap_floor = _gap_check(h, gap_floor, "placement")
    return stop, gap_floor


def measured_finger(h):
    q = h.rb.q()
    return max(0., 0.5 * (q[7] - q[8]))


def set_opening(h, width):
    """Position the finger actuator target and let the encoders settle at that opening.

    A 20 Hz action advances the Panda finger setpoint by about 10 mm total. Stopping continuous
    closing on the first encoder crossing overshoots by two more increments during transit.
    """
    rb = h.rb
    R, p = rb.eef_pose()
    target = float(np.clip(width, 0., manip.MAX_GAP))
    gripper = rb.robot.gripper

    def command_gap():
        # Panda position servo covers [0, 40] mm per joint across normalized [-1, 1].
        return 0.04 * (float(gripper.current_action[0]) + 1.) + 2.0 * manip.PAD_OFFSET

    initial = command_gap()
    cmd = -1. if initial < target else 1.
    for _ in range(16):
        gap = command_gap()
        if (cmd < 0 and gap >= target - 0.001) or (cmd > 0 and gap < target + 0.0095):
            break
        rb.step(R, p, grip=cmd)
    for _ in range(8):
        rb.step(R, p, grip=0.)
    actual = rb.finger_opening()
    h.log("r1_aperture", requested_mm=round(target * 1000, 1), command_mm=round(1000 * command_gap(), 1),
          gap_mm=round(actual * 1000, 1))
    return actual


def reach_mechanism(h, cands, part, allowed, skin, grip, finger):
    """Hand off at the sampler's actual standoff, clear of the stacked handles above and below it."""
    from traceplan.contract import EndCandidate
    from .snapshot import entity_of
    from .ucs_r1_placement import EntryRegion

    ent = entity_of(h, part.oid)
    ends, points = [], []
    hand, _, _ = h._hand_local(finger)
    for i, c in enumerate(cands[:6]):
        e = EndCandidate(c.R_contact, c.p_contact, q=c.q_handoff, approach=c.approach,
                         standoff=float(np.linalg.norm(c.p_contact - c.p_handoff)), entity=ent)
        e.k = i
        ends.append(e)
        points.extend([p + hand @ c.R_contact.T for p in (c.p_contact, c.p_handoff)])
    points = np.concatenate(points)
    h._r1_entry_region = EntryRegion(allowed, skin, points.min(0) - .012, points.max(0) + .012)
    try:
        res = h.tm.move(ends, "ucs_r1_standoff", grip, finger, entity=ent, approach=cands[0].approach,
                        goal_near=True, keep_ends=len(ends))
    finally:
        h._r1_entry_region = None
    if res is None or res.status != "done":
        return None
    h.log("r1_part_handoff", part=part.name, pose=cands[h.tm.last_end.k].name, gap_mm=1000*h.rb.finger_opening())
    return h.tm.last_end


def approach_mechanism(h, R, p, is_push):
    """Seat the pads from TRACE's standoff with the same measured compliant line as insertion."""
    plai = LeakyPLAICompliantController()
    plai.cfg = {**plai.cfg, "kp_contact_pos": 85.0, "kp_contact_ori": 70.0, "plai_pos_clamp": 0.025,
                "f_steady_cap": 9.0 if is_push else 12.0}
    plai.reset_state(*h.rb.eef_pose(), np.hstack(h.rb.wrench()))
    plai.apply_contact_gains(h.rb)
    try:
        stop, _ = _line(h, plai, R, p, None, grip=1.0 if is_push else 0.0)
    finally:
        LeakyPLAICompliantController.restore_nominal_gains(h.rb)
    h.log("r1_seat", stop=stop, gap_mm=round(1000 * h.rb.finger_opening(), 1),
          error_mm=round(1000 * np.linalg.norm(h.rb.eef_pose()[1] - p), 1))


def _reverse(h, visited, holding):
    from .harness import StageFailure

    for goal in reversed(visited):
        R, p = h.rb.eef_pose()
        if np.linalg.norm(p - goal) < 0.006:
            continue
        res = h.retreat(R, goal, grip=0.0, finger=measured_finger(h), tag="r1_reverse_held" if holding else "r1_release_back",
                        until_clear=False)
        remaining = float(np.linalg.norm(h.rb.eef_pose()[1] - goal))
        if holding and res is not None and res.status == "dropped":
            raise StageFailure("dropped_in_transit", phase="reverse_held")
        if (res is None or res.status != "done") and remaining > 0.012:
            raise StageFailure("reverse_corridor_blocked", holding=holding, remaining_mm=round(1000 * remaining, 1))


def _release_width(h, gap, entry):
    """Choose the measured opening from the free space outside each finger in its own opening axis."""
    R, p = h.rb.eef_pose()
    near = h.checker.near
    near._labels(h.scene)
    pts = (near.cloud[near.lab != h.held] - p) @ R
    outside = ((abs(pts[:, 1]) < manip.FINGER_Y + 0.004) & (pts[:, 2] > manip.FINGER_ROOT_Z - 0.003)
               & (pts[:, 2] < manip.TIP_Z + 0.004) & (abs(pts[:, 0]) > 0.5 * gap))
    wanted = 0.014 if entry != "from_above" else manip.MAX_GAP
    if np.any(outside):
        room = float(np.min(np.abs(pts[outside, 0])) - 0.5 * gap - manip.FINGER_T)
        wanted = min(wanted, max(0.006, 2 * (room - 0.002)))
    return min(manip.MAX_GAP, gap + wanted)


def execute_placement_contact(h, obj, dest, aim, rotation, waypoints, support_z):
    """Advance along a sampled corridor. Only the end of its final support window permits release."""
    from .harness import StageFailure

    rotation = np.asarray(rotation, float)
    goals = deque(np.asarray(p, float) for p in waypoints)
    final = goals[-1].copy()
    entry = aim["entry"]
    rb = h.rb
    visited = [rb.eef_pose()[1].copy()]
    gap_floor = _gap_check(h, 1000 * h._r1_gap_floor, "placement")
    plai = LeakyPLAICompliantController()
    plai.cfg = {**plai.cfg, "kp_contact_pos": 75.0, "kp_contact_ori": 60.0, "plai_pos_clamp": 0.022}
    plai.reset_state(*rb.eef_pose(), np.hstack(rb.wrench()))
    plai.apply_contact_gains(rb)
    adjustments = 0
    unloading = False
    try:
        while goals:
            goal = goals.popleft()
            begin = rb.eef_pose()[1]
            stop, gap_floor = _line(h, plai, rotation, goal, gap_floor, unloading=unloading)
            unloading = False
            R, p = rb.eef_pose()
            route_dir = _unit(goal - begin)
            end_remaining = final - p
            remaining_m = float(np.linalg.norm(end_remaining))
            payload = h._payload_world(R, p)
            height = float(np.min(payload[:, 2]) - support_z)
            final_leg = not goals
            in_window = final_leg and remaining_m <= 0.014 and abs(height) <= 0.016
            arrived = stop == "pose_arrived"
            if arrived and not final_leg:
                visited.append(p.copy())
                continue
            stalled = stop in ("segment_stall", "force_limit")
            evidence = {"object": obj.name, "destination": dest.name, "entry": entry, "stop": stop,
                        "hand_world_m": np.round(p, 4).tolist(), "remaining_to_endpoint_mm": round(1000 * remaining_m, 1),
                        "above_support_mm": round(1000 * height, 1), "gap_mm": round(1000 * rb.finger_opening(), 1),
                        "force_n": round(float(np.linalg.norm(rb.wrench()[0] - plai.w0[:3])), 1),
                        "segment_direction": h._dir_words(route_dir),
                        "segment_remaining_mm": round(1000 * float(np.linalg.norm(goal - p)), 1)}
            if in_window and (arrived or stalled):
                event = "pose_arrived" if arrived else "support_stall"
                h.ucs_store.update_held(R, p)
                h._v2_release_p = p.copy()
                gap_at_release = rb.finger_opening()
                target_gap = _release_width(h, gap_at_release, entry)
                opened = set_opening(h, target_gap)
                if opened < min(target_gap - 0.002, gap_at_release + 0.003):
                    h.log("r1_release_blocked", gap_mm=1000 * opened, target_mm=1000 * target_gap)
                    raise StageFailure("release_blocked", gap_mm=1000 * opened, requested_mm=1000 * target_gap)
                h.log("place_descend", status=event, **evidence)
                h._finish_release(obj, support_z, touched=stalled)
                LeakyPLAICompliantController.restore_nominal_gains(rb)
                _reverse(h, visited, holding=False)
                return {"status": "released", "checkpoint": event, "ended_on_contact": stalled,
                        "opening_mm": round(1000 * opened, 1), **evidence}
            evidence["nearest_obstacle"] = h.nearest_obstacle(payload, exclude=(obj.oid,))
            h.log("r1_early_stall", **evidence)
            try:
                action = _s1(h, "r1_held_checkpoint",
                         "You are viewing a held object stopped during placement. Use both current images and the "
                         "measured evidence to choose a local correction or another entry to the same destination. "
                         "For offset, first back up along the current segment by back_mm (0 to 40); then offset "
                         "right/up/away from head camera by signed millimeters (-40 to 40). The offset bypasses "
                         "the obstruction; the original landing point is retained. For change_entry choose a new "
                         "entry from the enum; the hand will retrace the corridor holding the object. If previous "
                         "corrections failed, prefer change_entry. Never release here.", 
                         {**evidence, "corrections_already_tried": adjustments}, RECOVERY_SCHEMA)
            except AstraError as e:
                raise StageFailure("held_checkpoint_unavailable", measured=evidence, error=str(e)) from e
            if action["action"] == "change_entry" or adjustments >= 2:
                LeakyPLAICompliantController.restore_nominal_gains(rb)
                _reverse(h, visited, holding=True)
                return {"status": "change_entry", "entry": action["entry"], "evidence": action["evidence"],
                        "stopped": evidence}
            adjustments += 1
            # Back away before stepping sideways. Rejoin the original segment beyond the obstruction.
            right = h.head0.T_wc[:3, 0].copy()
            right[2] = 0.0
            right = _unit(right)
            away = np.cross([0.0, 0.0, 1.0], right)
            if away @ h.head0.T_wc[:3, 2] < 0:
                away = -away
            back = p - route_dir * (np.clip(action["back_mm"], 0, 40) * 0.001)
            dx, dy, dz = np.clip([action["right_mm"], action["away_from_camera_mm"], action["up_mm"]], -40, 40) * 0.001
            offset = right * dx + away * dy + np.array([0.0, 0.0, dz])
            bypass = back + offset
            forward = p + route_dir * min(0.035, np.linalg.norm(goal - p)) + offset
            visited.append(p.copy())
            goals.extendleft(reversed([back, bypass, forward, goal]))
            unloading = True
    finally:
        LeakyPLAICompliantController.restore_nominal_gains(rb)


def linear_stroke(h, cand, R_contact, p_contact, mf, mode, span, allowed, own, part, result, w_free):
    push = mode == "push_close"
    n = _unit(np.asarray(mf["n"], float))
    direction = -n if push else n
    goal = ExecGoal(mode=mode, believed_tangent=direction, believed_axis=direction,
                    believed_anchor=p_contact, target_span=span, approach_axis=R_contact[:, 2])
    def checkpoint(disp, progress, tangent):
        frames = [h.capture(HEAD_CAMERA), h.capture(WRIST_CAMERA)]
        state = h._measure_state(part, mf, frames, part_pts=part.points + disp)
        h.log("r1_mechanism_continue", progress_m=round(progress, 3), state=h._state_words(state),
              hand_world_m=h.rb.eef_pose()[1], tangent=tangent, gap_mm=round(1000 * h.rb.finger_opening(), 1))

    with h._lrl_free(own):
        guard = h._lrl_guard(allowed + tuple(m.oid for m in h._contents_of(part)))
        run = run_mechanism(h, goal, w_free, guard=guard, checkpoint=checkpoint)
    displacement = run.pop("disp")
    travel = float(np.linalg.norm(displacement))
    how = "press" if push else "grip"
    attempt = {"status": "press_push" if push else "pull", "mode": how, "pose": cand.name,
               "travel_m": round(travel, 4), **run}
    result["attempts"].append(attempt)
    h.log("r1_mechanism_stroke", **attempt)
    R, p = h.rb.eef_pose()
    if not push:
        h.ex.gripper_to(2 * (cand.finger_open + manip.PAD_OFFSET))
    h.retreat(R, p - R_contact[:, 2] * 0.06, grip=1.0 if push else 0.0, speed=0.12,
              finger=0.0 if push else cand.finger_open, tag="r1_part_back")
    if push:
        h.ex.gripper(-1.0, max_steps=10)
    return {"mode": how, "travel": travel, "stop": run["stop"], "d": direction, "disp": displacement,
            "point": p_contact, "family": cand.name, "normal": n}
