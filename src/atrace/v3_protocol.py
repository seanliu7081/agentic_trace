"""Native Astra V3 batch contract over TRACE's calibrated robot and transport."""
from __future__ import annotations

from collections import deque
from importlib import import_module, util
import json
from pathlib import Path
import sys

import numpy as np

from .geometry import mat_to_quat_wxyz, quat_wxyz_to_mat
from .llm import image_part, text_part


def _native_package():
    # Use a private namespace so the TRACE envelope has no effect on other policies.
    root = Path(__file__).resolve().parents[2]
    src = (root / "vendor/v3_r1" if root.parent.name == "builds"
           else Path("/workspace/astra_harness_v3_r1/src"))
    name = "_atrace_native_v3_r1"
    if name not in sys.modules:
        spec = util.spec_from_file_location(name, src / "gpt_field/__init__.py",
                                            submodule_search_locations=[str(src / "gpt_field")])
        package = util.module_from_spec(spec)
        sys.modules[name] = package
        spec.loader.exec_module(package)
    return name


_pkg = _native_package()
geometry = import_module(f"{_pkg}.astranomy_agentic_geometry")
native = import_module(f"{_pkg}.foundation_vision_harness_V3.client")
fragments = import_module(f"{_pkg}.agent_speedup_v2_user_check_fragments")
fragments.PROFILES["transit"].update(target_translation_m=1., target_rotation_rad=3.15)
ProtocolRepairError = native.ProtocolRepairError
TransitObstacleMap = fragments.TransitObstacleMap
harness_schema = native.harness_schema
validate_contract = native.validate_contract
validate_geometry_metadata = geometry.validate_geometry_metadata
FORMAT_NAME = "foundation_vision_harness_V3_contract"

# Keep the native manipulation language. Update its two changed instruments.
INSTRUCTIONS = native.INSTRUCTIONS.replace(
    "Transit target envelope is .50 m / 1.2 rad;", "Transit target envelope is 1.0 m / 3.15 rad;"
).replace(
    "The harness supplies primitive budgets:\ntransit120, contact80, open16, close20.",
    "The native transit120, contact80, open16 and close20 labels do not cap\n"
    "physical duration. A transit follows its planned route, contact tracks measured\n"
    "pose arrival, and open/close require stable measured finger spacing after\n"
    "their minimum settling steps. A physical interruption returns control.\n"
    "Wait holds for exactly the requested steps unless interrupted."
).replace(
    "The existing transit router checks the grip-site route against these boxes;\n"
    "contact motions do not use that router. Known-robot constraints are separate.\n"
    "Neither a clear route nor this interface certifies whole-robot/environment\n"
    "collision freedom. Plan clearance for the arm and any carried object yourself.",
    "TRACE routes transit through a persistent ray-carved RGB-D voxel map, checking\n"
    "the whole arm and attached payload. Your avoid_boxes are optional additional\n"
    "transit obstacles. Contact motions do not plan detours: fingertips and any held\n"
    "payload may make compliant contact (yielding laterally along constrained arcs or rails\n"
    "under external force, and relaxing singular wrist axes near full arm extension), while\n"
    "the arm and palm housing stop on approaching observed scene obstacles, or return kinematic_reach_limit at full arm extension."
).replace("requests DA3 depth only without\nloading SAM", "uses calibrated RGB-D depth without\nquerying SAM"
).replace("SAM supplies masks and DA3 supplies predicted geometry when available; results",
          "SAM 3.1 supplies masks and calibrated RGB-D supplies measured geometry; results"
).partition("\nTransit command cap:")[0].rstrip() + (
    "\nPerspective foreshortening in a single oblique RGB view can hide fore-aft support offset "
    "or millimeter-scale closure gaps; cross-check both cameras or request calibrated RGB-D "
    "measurements when seating alignment or flush closure is ambiguous.\n"
)


class V3Protocol:
    """One instance per episode. All sensor fields reference the rendered observation."""

    def __init__(self, harness):
        self.h = harness
        self.rb = harness.rb
        self.model = self.rb.model
        q = self.rb.q()[None]
        rotations, positions = self.model.fk(q)
        site, _ = self.model.site_pose(q, rotations, positions)
        hand = rotations[0, self.model.body_names.index("robot0_right_hand")]
        self.hand_to_site = hand.T @ site[0]
        self._last_hand_q = None
        self.history = deque(maxlen=native.HISTORY_CONTRACTS)
        harness.log("v3_frame_bridge", hand_to_site=self.hand_to_site.tolist(),
                    rotation_roundtrip_error=float(np.max(np.abs(hand @ self.hand_to_site - site[0]))))

    def site_rotation(self, hand_quaternion_wxyz):
        return quat_wxyz_to_mat(hand_quaternion_wxyz) @ self.hand_to_site

    def measured_pose(self, q=None):
        q = self.rb.q() if q is None else q
        site, position = self.model.site_pose(q)
        hand_q = mat_to_quat_wxyz(site[0] @ self.hand_to_site.T)
        if self._last_hand_q is not None and hand_q @ self._last_hand_q < 0:
            hand_q *= -1
        self._last_hand_q = hand_q
        closure = np.clip(1. - (q[7] - q[8]) / .08, 0., 1.)
        return np.r_[position[0], hand_q, closure].tolist()

    def _calibration(self, head, wrist):
        cameras = {}
        for label, frame in (("external", head), ("wrist", wrist)):
            if frame.rgb.shape != (512, 512, 3):
                raise ValueError(f"{label} requires native upright 512x512 RGB")
            if label == "wrist":
                rotations, positions = self.model.wrist_camera_pose(frame.q)
                rotation, position = rotations[0], positions[0]
                source = "observed_robot_pose_fixed_mount"
            else:
                rotation = frame.T_wc[:3, :3] @ np.diag([1., -1., -1.])
                position = frame.T_wc[:3, 3]
                source = "fixed_world_camera"
            fx, fy = frame.K[0, 0], frame.K[1, 1]
            cameras[label] = {
                "mujoco_name": frame.name, "pose_source": source,
                "fovy_deg": float(np.degrees(2 * np.arctan(256. / fy))),
                "focal_length_px": [fx, fy], "principal_point_px": [255.5, 255.5],
                "position_world_m": position.tolist(), "rotation_world_from_camera": rotation.tolist(),
            }
        return validate_geometry_metadata({"schema_version": geometry.GEOMETRY_VERSION,
            "frame": "simulation_world", "image": {"width": 512, "height": 512, **geometry._IMAGE_CONSTANTS},
            "gripper": geometry._GRIPPER, "cameras": cameras})

    def _capabilities(self):
        from .v3_measure import VISION_CAPABILITIES
        caps = fragments.fragment_capabilities()
        profiles = caps["profiles"]
        profiles["transit"] = {key: profiles["transit"][key]
                               for key in ("target_translation_m", "target_rotation_rad")}
        return {"skills": caps["skills"], "profiles": profiles,
                "minimum_gripper_steps": caps["minimum_gripper_steps"], "vision": VISION_CAPABILITIES,
                "batch_execution": "measured motion arrival or finger-gap settling; native duration labels are not step caps; wait takes its specified steps unless interrupted; visual checkpoints return to Astra",
                "grasp_evidence": "finger gap and RGB; stable gap does not establish holding",
                "environment_constraints": "TRACE whole-arm and attached payload on RGB-D voxels (optional extra transit boxes); contact guards arm and palm against observed RGB-D obstacles",
                "robot_constraints": "known joints and sampled self geometry"}

    def request(self, head, wrist, context):
        if head.step != wrist.step or head.step != self.rb.steps or not np.array_equal(head.q, wrist.q):
            raise ValueError("V3 RGB views and proprioception must refer to one robot state")
        if set(context) - native.CONTEXT_KEYS:
            raise ValueError(f"unexpected V3 context keys: {set(context) - native.CONTEXT_KEYS}")
        step = int(head.step)
        current = native._public({**context, "task_prompt": self.h.instruction,
            "step": step, "frame_id": step, "gripper_command": "close" if self.rb.grip_cmd > 0 else "open",
            "capabilities": self._capabilities()})
        fields = {"request": "harness", "task": self.h.instruction, "step": step, "frame_id": step,
            "robot_pose_wxyz": self.measured_pose(head.q), "finger_joints_m": head.q[7:9].tolist(),
            "joint_position_rad": head.q[:7].tolist(), "joint_velocity_rad_s": self.rb.joint_vel()[:7].tolist(),
            "geometry": self._calibration(head, wrist), "context": current}
        content = [text_part(json.dumps(fields, ensure_ascii=False, allow_nan=False, separators=(",", ":")))]
        for label, frame in (("External", head), ("Wrist", wrist)):
            content.extend((text_part(f"{label} upright RGB, frame {step}, observation step {step}"),
                            image_part(frame.rgb)))
        self.h.log("v3_request", frame_id=step, history_contracts=len(self.history), calibration=geometry.GEOMETRY_VERSION,
                   wrist_pose_source=fields["geometry"]["cameras"]["wrist"]["pose_source"],
                   robot_pose_wxyz=fields["robot_pose_wxyz"])
        raw, _ = self.h.astra.call(FORMAT_NAME, INSTRUCTIONS, content, harness_schema(), effort="high",
                                   history=list(self.history))
        answer = validate_contract(raw, frame_id=step, image_shape=head.rgb.shape[:2])
        summary = {"historical_contract_frame": step, "status": answer["status"], "why": answer["why"][:240],
            "segments": [{k: s[k] for k in ("id", "object", "checkpoint")} |
                         {"skill": s["candidates"][0]["skill"], "candidate_count": len(s["candidates"])}
                         for s in answer["segments"]],
            "measurement_intents": [{k: m[k] for k in ("id", "kind", "query", "view", "frame_id")}
                                    for m in answer["measurements"]]}
        self.history.append({"role": "assistant", "content": json.dumps(summary, ensure_ascii=False)})
        return answer
