"""Pixel-grounded contact queues. Each proposal belongs to its own pair of RGB-D frames."""
import time

import numpy as np

from .geometry import frame_from_axes
from .llm import text_part
from .motion import Attached
from .perception import ObjectModel, grow_region, mask_points
from .portal_contact import gripper, move
from .portal_motion import portal_transit
from .sim_iface import HEAD_CAMERA, WRIST_CAMERA


def obj(**fields):
    return {"type": "object", "properties": fields, "required": list(fields), "additionalProperties": False}


def enum(*values):
    return {"type": "string", "enum": list(values)}


TEXT, NULL = {"type": "string"}, {"type": "null"}
LABEL = {"type": ["string", "null"]}
CM = {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3}
PIXEL = dict(view=enum("head", "wrist"), u={"type": "integer"}, v={"type": "integer"})
TARGET = {"anyOf": [obj(**PIXEL, offset_cm=CM), obj(delta_cm=CM)]}
AXES = {name: np.eye(3)[i] * sign for i, pair in enumerate([("right", "left"), ("inward", "outward"), ("up", "down")])
        for name, sign in zip(pair, [1, -1])}
AXES.update({f"{a}_{b}": AXES[a] + AXES[b] for a in ("inward", "outward")
             for b in ("left", "right", "up", "down")})
AXES.update({f"{a}_{b}": AXES[a] + AXES[b] for a in ("left", "right") for b in ("up", "down")})
AXIS = enum(*AXES)
ROTATION = {"anyOf": [enum("keep"), obj(approach=AXIS, jaw=AXIS)]}
COMMON = dict(target=LABEL, destination=LABEL, checkpoint={"type": "boolean"})
SEGMENTS = [obj(op=enum("transit"), position=TARGET, orientation=ROTATION, **COMMON),
            obj(op=enum("travel", "touch"), position=TARGET, **COMMON),
            obj(op=enum("gripper"), action=enum("close", "open"),
                payload={"anyOf": [NULL, obj(name=TEXT, **PIXEL)]}, **COMMON)]
SCHEMA = obj(intent=TEXT, status=enum("execute", "complete"),
             segments={"type": "array", "items": {"anyOf": SEGMENTS}, "maxItems": 5})

PROMPT = """Operate the Panda with fresh head and wrist images. You own the sequence and visual decisions.
For execute send 1–5 segments. Pixels (u right, v down, origin top left) address the actual pictured surface,
in its original image. A pixel plus offset_cm aims the MIDPOINT BETWEEN THE TWO FINGER PADS at that location.
A delta_cm moves the pad midpoint from its measured position at segment start. All centimeter triples including
wrist pixel offsets use the FIXED HEAD TABLE frame: +right along head-image right, +inward horizontally away
from the head camera across the table, +up vertically. approach points from palm to fingertips; jaw points along
finger closure. Use orthogonal directions, or keep. Estimate orientation from perspective and object geometry.
transit is the only free-flight motion. Aim for an empty portal usually 5–8 cm outside the intended contact,
with room for both fingers and any payload. Only transit changes orientation. If TRACE refuses, adjust the portal
or wrist orientation. Approaching with travel from far away bypasses safe planning. At the portal use touch to
seek support (stopping at a surface is success), or travel to cover an intended displacement while maintaining
grip. Early travel stall aborts the entire remaining queue, including release. For a grasp, reach the feature
BETWEEN the pads before closing. To pull/press, follow the actual movable feature. When carrying, compensate for
the offset between grasp point and object base. Set down onto support before opening, then withdraw clear.
Opening inside a tight space only releases by a few millimeters. In open space open again before a wider grasp.
For opening/closing a mechanism, inspect its entire stroke. Opening means wide, usable access near its open
endpoint; closing means flush and fully seated. After a partial displacement or lost grip, regrasp the new
position or press the accessible moving surface along its new tangent until the requested state is visible.
Before moving anything, consider whether it will block access to the next grasp. If needed, stage a portable
object in a clear reachable spot first and reacquire it after the obstructing geometry has moved.
Use a short target noun phrase naming what you intentionally interact with, destination naming the support to
place onto/into if applicable. For a free retreat both are null. For close on a portable object supply payload:
its short segmentation noun and a visible pixel on its body in these images. For fixture grips and for open
set payload=null. Set checkpoint on the last action needing fresh visual verification; later actions are discarded.
Remember completed subgoals. A complete proposal has zero segments, only after seeing the entire requested goal,
gripper released and physically withdrawn at least 4 cm. Keep intent to one sentence."""


def position(target, frames, axes, origin):
    if "delta_cm" in target:
        return origin + axes @ np.asarray(target["delta_cm"]) * 0.01
    fr = frames[target["view"]]
    u, v = target["u"], target["v"]
    if not (0 <= v < fr.depth.shape[0] and 0 <= u < fr.depth.shape[1] and 0.02 < fr.depth[v, u] < 5):
        raise ValueError("anchor has no valid depth in the specified image")
    depth = fr.depth[v, u]
    cam = np.array([(u + 0.5 - fr.K[0, 2]) / fr.K[0, 0], (v + 0.5 - fr.K[1, 2]) / fr.K[1, 1], 1.0])
    return fr.T_wc[:3, 3] + fr.T_wc[:3, :3] @ (cam * depth) + axes @ np.asarray(target["offset_cm"]) * 0.01


def payload_geometry(h, anchor, frames):
    fr, u, v, name = frames[anchor["view"]], anchor["u"], anchor["v"], anchor["name"]
    if not (0 <= v < fr.depth.shape[0] and 0 <= u < fr.depth.shape[1]):
        raise ValueError("payload pixel outside the selected image")
    det = h.mask_for_point(fr, [name], (u, v))
    mask = det[0] if det is not None else grow_region(fr, (v, u), h.table_z)
    model = ObjectModel(h._new_oid(), name, name, "target", h.table_z)
    model.add_points(mask_points(fr, mask))
    if len(model.points) < 8:
        raise ValueError("payload surface unavailable; point on visible body in either view")
    return model


def detach(h):
    if h.held is not None:
        del h.objects[h.held]
    h.held = h.held_width = h.checker.attached = None


def run_portal(h, head, wrist):
    rb = h.rb
    right = head.T_wc[:3, 0].copy()
    right[2] = 0
    right /= np.linalg.norm(right)
    axes = np.column_stack([right, np.cross([0, 0, 1], right), [0, 0, 1]])
    history, grasped, contact_site, queue = [], None, None, 0
    released, entered = rb.grip_cmd < 0, False
    while h.elapsed() < h.max_wall_s:
        if queue:
            head, wrist = h.capture(HEAD_CAMERA), h.capture(WRIST_CAMERA)
            h.frames = [head, wrist]
            h.integrate(h.frames)
        frames = {"head": head, "wrist": wrist}
        R, p = rb.eef_pose()
        gap = rb.finger_opening()
        pads = p + np.array([[-.5], [.5]]) * gap * R[:, 0]
        pixels = {key: np.round(fr.project(pads)[0]).astype(int).tolist() for key, fr in frames.items()}
        separation = 0 if contact_site is None else np.linalg.norm(p - contact_site) * 100
        def nearest_axis(vector):
            return max(AXES, key=lambda k: (axes.T @ vector) @ AXES[k] / np.linalg.norm(AXES[k]))

        feedback = (f"Current two inner pad centers in pixels {pixels}, "
                    f"approach {nearest_axis(R[:, 2])}, jaw {nearest_axis(R[:, 0])}, "
                    f"gap {1000*gap:.1f} mm, grasped {grasped}, "
                    f"withdrawal {separation:.1f} cm. Recent intentions and measured outcomes:\n" + "\n".join(history[-14:]))
        t = time.time()
        plan, record = h.astra.call("portal_queue", PROMPT, h.task_parts() + [text_part(feedback)]
                                    + h.head_and_wrist_content(head, wrist), SCHEMA)
        h._tick("model_wait", t)
        queue += 1
        h.log("portal_queue", queue=queue, proposal=plan, feedback=feedback, record=record)
        history.append(plan["intent"])
        if plan["status"] == "complete":
            if not plan["segments"] and released and grasped is None and h.held is None and separation >= 4:
                h.finished = True
                return "finished"
            history.append("Completion needs empty released gripper and measured withdrawal; use open/retreat.")
            continue
        segments = plan["segments"]
        if not segments:
            history.append("Send 1 to 5 segments to execute.")
            continue
        for i, seg in enumerate(segments):
            op, (R, p) = seg["op"], rb.eef_pose()
            tags = dict(queue=queue, index=i, segment=seg)
            h.log("portal_segment_start", **tags, tcp_xyz=p)
            try:
                if op == "gripper":
                    item = seg["payload"] if seg["action"] == "close" else None
                    model = payload_geometry(h, item, frames) if item and h.held is None else None
                    if model is not None:
                        full, _ = h.payload_model(model)
                    if seg["action"] == "close":
                        released = False
                    result = gripper(h, seg["action"])
                    if result["ok"]:
                        contact_site = rb.eef_pose()[1].copy()
                        if seg["action"] == "close":
                            grasped = seg["target"] or (model.name if model else "gripped feature")
                            if model is not None:
                                R, p = rb.eef_pose()
                                h.checker.attached = Attached(model.oid, (full-p) @ R, 0, (model.points-p) @ R, R[2])
                                model.held = True
                                h.held, h.held_width, h.objects[model.oid] = model.oid, rb.finger_opening(), model
                        else:
                            released, grasped = True, None
                            detach(h)
                else:
                    goal = position(seg["position"], frames, axes, p)
                    if op == "transit":
                        rot = seg["orientation"]
                        if rot != "keep":
                            z, x = (axes @ AXES[rot[k]] for k in ("approach", "jaw"))
                            if np.linalg.norm(np.cross(z, x)) < 1e-5:
                                raise ValueError("approach and jaw must span two axes")
                            R = frame_from_axes(z, x)
                        direction = None
                        if i+1 < len(segments) and segments[i+1]["op"] in ("touch", "travel"):
                            direction = position(segments[i+1]["position"], frames, axes, goal) - goal
                        result = portal_transit(h, R, goal, direction, symmetric=(rot != "keep" and grasped is None))
                        entered |= result["ok"]
                    else:
                        if not entered:
                            raise ValueError("reach a certified free-space portal before contact travel")
                        result = move(h, op, goal - p)
                        if op == "touch" or seg["target"] is not None:
                            contact_site = rb.eef_pose()[1].copy()
            except ValueError as error:
                result = {"ok": False, "stop": str(error)}
            if result.get("stop") in ("grip_lost", "grasp_empty"):
                grasped = None
                detach(h)
            gap = result.setdefault("gap_mm", round(1000 * rb.finger_opening(), 1))
            held = h.objects[h.held].name if h.held is not None else None
            h.log("portal_segment_end", **tags, tcp_xyz=rb.eef_pose()[1], result=result, held=held, grasped=grasped)
            stop = result.get("stop") or result.get("reason")
            measured = f", {result['actual_cm']:.1f}/{result['requested_cm']:.1f} cm" if "actual_cm" in result else ""
            if "observed_arm_clearance_mm" in result:
                measured += f", upstream arm clearance {result['observed_arm_clearance_mm']} mm (need {result['required_mm']} mm)"
            command = seg.get("position", seg.get("action"))
            rotation = seg.get("orientation", "")
            history.append(f"{op} {command} {rotation} {seg['target']}: {stop}{measured}, gap {gap:.1f} mm.")
            if not result["ok"] or seg["checkpoint"]:
                h.log("portal_checkpoint", queue=queue, index=i, suspended=not result["ok"], discarded=len(segments)-i-1)
                break
    return "timeout"
