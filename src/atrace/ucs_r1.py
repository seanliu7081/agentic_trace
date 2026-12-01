"""Transfer loop for UCS with visual contact checkpoints."""
from __future__ import annotations

import numpy as np
from scipy import ndimage

from .perception import voxel_down


def update_released_pose(h, obj, frames):
    """Fit the shape frozen at grasp to fresh, robot-masked depth after withdrawal."""
    entity = h.ucs_store.entities.get(obj.oid)
    if entity is None:
        return False
    pred = entity.world_points()
    lo, hi = pred.min(0) - 0.06, pred.max(0) + 0.06
    clouds = []
    for frame in frames:
        mask = ~ndimage.binary_dilation(frame.robot_mask, iterations=3)
        pts, _ = frame.backproject(mask=mask, stride=1)
        keep = np.all((pts >= lo) & (pts <= hi), axis=1) & (pts[:, 2] > h.table_z + 0.003)
        clouds.append(pts[keep])
    for other in h.objects.values():
        if other.oid != obj.oid and not other.held and not getattr(other, "virtual", False):
            h.ucs_store.register_seen(other.oid, other.name, voxel_down(other.points, 0.004))
    fit = h.ucs_store.on_release_and_icp(obj.oid, voxel_down(np.concatenate(clouds), 0.004))
    h.log("ucs_r1_release_icp", object=obj.name, **fit)
    if fit["verified"]:
        pts = entity.world_points()
        obj.support_z = float(pts[:, 2].min()) - 0.002
        obj.set_points(pts)
        h._forget_free(pts)
    return fit["verified"]


def place_object(h, obj, dest, st, place_pt, result, aim):
    from .harness import StageFailure, V2_TRIES
    from .ucs_r1_contact import execute_placement_contact
    from .ucs_r1_placement import plan_and_reach

    release = st.get("release") or "place"
    notes = []
    for attempt in range(V2_TRIES):
        if aim is None:
            aim = h._v2_pose(obj, dest, st, release, notes, place_pt)
        candidate = plan_and_reach(h, obj, dest, st, aim)
        if candidate is None:
            put = {"status": "standoff_unreachable", "detail": h.last_move}
        else:
            used_aim = {**aim, "entry": candidate["entry"]}
            put = execute_placement_contact(h, obj, dest, used_aim, candidate["rotation"],
                                            candidate["waypoints"], candidate["support_z"])
        note = {"phase": "place", "aim_pixel": aim.get("pixel"), "requested_entry": aim.get("entry"), **put}
        notes.append(note)
        result["attempts"].append(note)
        if put["status"] == "change_entry":
            aim = {**aim, "entry": put["entry"]}
            continue
        if put["status"] != "released":
            aim = None
            continue
        look, next_aim = h._v2_look(obj, dest, st, release, put, notes[:-1])
        check = {"satisfied": look.get("done") is True, "by": "system1_look", "evidence": look.get("evidence")}
        result["relation_check"] = check
        note["check"] = check
        h.log("placed", object=obj.name, check=check)
        if check["satisfied"]:
            return True
        if look.get("done") is None or attempt + 1 == V2_TRIES:
            break
        if not look.get("refreshed") and not h.relocate_object(obj, obj.centroid):
            raise StageFailure("object_lost_after_release", evidence=check)
        # A correction pixel from the released checkpoint uses the same view coordinates as PLACE_POSE.
        aim = {**next_aim, "entry": aim.get("entry")} if next_aim is not None else None
        if aim is None:
            aim = h._v2_pose(obj, dest, st, release, notes, place_pt, before_grasp=True)
        h.grasp_object(obj, st, result, entry=aim.get("entry"))
    raise StageFailure("placement_failed", object=obj.name, attempts=notes[-3:], holding=h.held == obj.oid)
