"""Scoped measurements on the exact upright RGB-D pair submitted to Astra."""
from __future__ import annotations

from time import monotonic

import numpy as np

from .sim_iface import HEAD_CAMERA, WRIST_CAMERA

VISION_CAPABILITIES = {
    "mode": "on-demand", "enabled": True, "kinds": ["segment", "point", "surface"],
    "sam": "SAM3.1 text masks on requested queries", "depth": "calibrated measured RGB-D",
    "coordinates": "processed upright image pixels (u,v), integer pixel centers; world metres",
    "point_requires_pixel": True, "surface_requires_query_region_or_pixel": True,
    "query_requests_mask_evidence": True, "action_gate": False, "coordinate_overrides": False,
}


def _crossview(points, view, frames, detections=None):
    other = "wrist" if view == "external" else "external"
    frame = frames[other]
    uv, z = frame.project(points)
    uv -= .5  # Frame.project uses edge coordinates; the V3 contract uses integer pixel centers.
    h, w = frame.depth.shape
    inside = (np.isfinite(uv).all(1) & (z > 0) & (uv >= 0).all(1) & (uv <= [w-1, h-1]).all(1))
    cols, rows = np.floor(np.where(inside[:, None], uv, 0) + .5).astype(int).T
    observed = frame.depth[rows, cols]
    comparable = inside & np.isfinite(observed) & (observed > .02) & (observed < 5.)
    delta = z - observed
    tolerance = .003 + 2 * z / min(frame.K[0, 0], frame.K[1, 1])  # two pixel footprints plus 3 mm
    agreed = comparable & (np.abs(delta) <= tolerance)
    conflict = comparable & (delta < -tolerance)
    occluded = comparable & (delta > tolerance)
    baseline = np.linalg.norm(frame.T_wc[:3, 3] - frames[view].T_wc[:3, 3])
    independent = bool(baseline > .001)
    observation = {"view": other, "independent": independent, "status": "not_comparable",
                   "surface_agreement": int(agreed.sum()), "front_conflict": int(conflict.sum()),
                   "occluded": int(occluded.sum()), "not_comparable": int((~comparable).sum())}
    if conflict.any():
        observation["status"] = "front_conflict"
    elif agreed.any():
        observation["status"] = "surface_agreement"
    elif occluded.any():
        observation["status"] = "occluded"
    if len(points) == 1 and comparable[0]:
        observation.update(pixel=uv[0].tolist(), projected_depth_m=float(z[0]),
                           measured_depth_m=float(observed[0]), difference_m=float(delta[0]),
                           tolerance_m=float(tolerance[0]))
        if detections is not None:
            observation["requested_mask_support"] = any(mask[rows[0], cols[0]].item() for mask, _ in detections)
    return {"status": "conflicting" if independent and conflict.any() else
            "consistent" if independent and agreed.any() else "single_view_unverified",
            "supporting_views": [view] + ([other] if independent and agreed.any() else []),
            "conflicting_views": [other] if independent and conflict.any() else [],
            "observations": [observation], "agreement_is_accuracy_certificate": False}


def _normal(points):
    if len(points) < 6:
        return None
    _, s, axes = np.linalg.svd(points - points.mean(0), full_matrices=False)
    if s[1] < 1e-8 or s[2] > .2 * s[1]:
        return None
    return {"normal_world": axes[-1].tolist(), "sign": "unoriented", "fit": "measured_points_plane",
            "flatness_ratio": float(s[2] / s[1])}


def _measure_one(request, frames, segmenter):
    view, kind, query = (request[k] for k in ("view", "kind", "query"))
    pixel, region = request["pixel"], request["region"]
    frame = frames[view]
    h, w = frame.depth.shape
    scope = np.ones((h, w), bool)
    if region is not None:
        x0, y0 = np.floor(region[:2]).astype(int)
        x1, y1 = np.ceil(region[2:]).astype(int)
        scope[:] = False
        scope[y0:y1, x0:x1] = True
    if pixel is not None:
        u, v = np.floor(np.asarray(pixel) + .5).astype(int)
    if kind == "surface" and region is None and pixel is not None:
        scope[:] = False
        scope[max(0, v-3):v+4, max(0, u-3):u+4] = True

    summaries = []
    selected = scope.copy() if query is None else np.zeros_like(scope)
    matches = 0
    if query is not None:
        for mask, score in segmenter.detect(frame.rgb, query):
            scoped = mask & scope
            rows, cols = np.nonzero(scoped)
            if len(rows):
                selected |= scoped
                summaries.append({"bbox_pixels": [int(cols.min()), int(rows.min()), int(cols.max()+1), int(rows.max()+1)],
                                  "area_pixels": len(rows), "score": float(score), "score_calibrated": False})
                if kind == "point":
                    matches += int(scoped[v, u])
        if not summaries:
            raise ValueError("requested_mask_unobserved")
    result = {"source": "SAM3.1_query_masks" if kind == "segment" else "calibrated_RGBD_on_requested_rays",
              "view": view, "query": query, "region": region, "status": "ok", "mask_candidates": summaries,
              "mask_candidate_count": len(summaries), "uncertainty_calibrated": False,
              "identity_verified": False, "complete_object_extent": False}
    if kind == "segment":
        return result
    if kind == "point":
        if not selected[v, u]:
            raise ValueError("selected_pixel_outside_requested_material")
        depth = float(frame.depth[v, u])
        if not .02 < depth < 5.:
            raise ValueError("selected_pixel_depth_unavailable")
        patch = np.zeros_like(scope)
        patch[max(0, v-2):v+3, max(0, u-2):u+3] = True
        selected &= patch
        # A patch straddling a depth edge can fit a fictitious plane between two surfaces.
        selected &= np.abs(frame.depth - depth) <= .003 + 4 * depth / frame.K[0, 0]
    points, rc = frame.backproject(selected)
    if not len(points):
        raise ValueError("requested_depth_unobserved")
    depths = frame.depth[rc[:, 0], rc[:, 1]]
    sample = points if len(points) <= 2048 else points[np.linspace(0, len(points)-1, 2048, dtype=int)]
    result.update(observed_samples=len(points), local_normal=_normal(sample), verified=False,
                  depth_range_m=[float(depths.min()), float(depths.max())], geometry_is_prediction=False,
                  depth_q10_q90_m=np.quantile(depths, [.1, .9]).tolist(), action_authorized_by_measurement=False)
    if kind == "point":
        ray = np.linalg.solve(frame.K, np.r_[np.asarray(pixel) + .5, 1.])
        point = frame.T_wc[:3, :3] @ (ray * depth) + frame.T_wc[:3, 3]
        other = frames["wrist" if view == "external" else "external"]
        detections = None
        if query is not None:
            try:
                detections = segmenter.detect(other.rgb, query)
            except Exception as exc:
                result["other_view_mask_error"] = str(exc)[:240]
        result.update(pixel=pixel, point_world_m=point.tolist(), depth_m=depth,
                      mask_matches_at_pixel=matches if query is not None else None,
                      position_source="selected_material_pixel", whole_object_centroid_used=False,
                      crossview=_crossview(point[None], view, frames, detections))
    else:
        result.update(visible_bounds_m=[points.min(0).tolist(), points.max(0).tolist()],
                      identity_ambiguous=len(summaries) > 1, crossview=_crossview(sample, view, frames),
                      scope_identity="union_of_requested_visible_masks" if query is not None else "requested_image_region")
    return result


def measure(frames, requests, frame_id, segmenter, *, captured_at_s=None):
    """Measure previously validated V3 requests on their bound pair of SimRobot frames."""
    started = monotonic()
    named = {frame.name: frame for frame in frames}
    frames = {"external": named[HEAD_CAMERA], "wrist": named[WRIST_CAMERA]}
    results = []
    for request in requests:
        result = {key: request.get(key) for key in ("id", "kind", "view", "frame_id")}
        try:
            if request["frame_id"] != frame_id or frames["external"].step != frames["wrist"].step:
                raise ValueError("measurement_source_frame_mismatch")
            result.update(_measure_one(request, frames, segmenter))
        except Exception as exc:
            result.update(status="unavailable", reason=str(exc)[:240], error_type=type(exc).__name__)
        result.update(captured_at_s=captured_at_s, measured_at_s=monotonic())
        results.append(result)
    available = sum(item["status"] == "ok" for item in results)
    now = monotonic()
    age = None if captured_at_s is None else now - captured_at_s
    for item in results:
        item.update(generated_at_s=item["measured_at_s"], served_at_s=now, age_s=age)
    return {"frame_id": frame_id, "captured_at_s": captured_at_s, "generated_at_s": now, "age_s": age,
            "mode": "on-demand", "source": {"depth": "SimRobot calibrated RGB-D", "sam": "Sam3Segmenter 3.1",
                                           "raster": "upright RGB", "coordinate_convention": "world metres"},
            "status": "ok" if results and available == len(results) else "partial" if available else "unavailable",
            "results": results, "elapsed_s": now-started, "measurement_is_control_gate": False,
            "unknown_space_is_free": False}
