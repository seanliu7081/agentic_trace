"""Whole-stroke placement from the System 1 pixel, entry side and observed fixture."""
from __future__ import annotations

from dataclasses import replace
from itertools import combinations
import time

import mujoco
import numpy as np
from scipy.spatial import cKDTree
from traceplan.contract import EndCandidate

from .geometry import rot_z
from .perception import voxel_down
from .snapshot import entity_names
from .ucs import WholeStrokeSampler

UP = np.array([0., 0., 1.])


def fixture_hollow_oids(h, hollow):
    """Only insert observed shells for receptacles, articulated bodies and their cabinets."""
    out = set(hollow)
    for stage in (h.program or {}).get("stages", []):
        if stage.get("op") == "actuate" and stage.get("goal") in ("open", "closed"):
            oid = h.id_map.get(stage["object"])
            if oid is not None:
                out.add(oid)
    todo = list(out)
    while todo:
        obj = h.objects.get(todo.pop())
        if obj is None:
            continue
        relatives = [m.oid for m in h.objects.values() if m.part_of == obj.oid]
        if obj.part_of is not None:
            relatives.append(obj.part_of)
        for oid in relatives:
            if oid not in out:
                out.add(oid)
                todo.append(oid)
    return out


class EntryRegion:
    """TRACE hand/payload fields near the candidate mouths. The arm still sees every surface."""

    def __init__(self, oids, skin, lo, hi):
        self.oids = tuple(oids)
        self.lo, self.hi = lo, hi
        skin = skin[np.all((skin >= lo - .025) & (skin <= hi + .025), axis=1)]
        self.skin = voxel_down(skin, .007)
        self.source = self.filtered = None

    def snapshot(self, h, snap):
        if self.source is snap:
            return self.filtered
        scene = h.scene
        a = np.clip(scene.index(self.lo), 0, np.array(scene.shape) - 1)
        b = np.clip(scene.index(self.hi), a, np.array(scene.shape) - 1)
        sub = tuple(slice(i, j + 1) for i, j in zip(a, b))
        occ, unknown = snap.occ.copy(), snap.unknown.copy()
        labels = snap.labels[sub]
        target = np.isin(labels, self.oids)
        if len(self.skin):
            idx = np.argwhere(occ[sub] & (labels == 0))
            centers = scene.lo + (idx + a + .5) * scene.res
            d, _ = cKDTree(self.skin).query(centers, distance_upper_bound=.015)
            target[tuple(idx[np.isfinite(d)].T)] = True
        occ[sub] &= ~target
        unknown[sub] = False
        skin = [(self.skin, .015, True)] if len(self.skin) else []

        def exact(pts, exclude=(), unknown=True):
            pts = np.asarray(pts, float).reshape(-1, 3)
            inside = np.all((pts >= self.lo) & (pts <= self.hi), axis=1)
            dist = np.empty(len(pts))
            if np.any(~inside):
                dist[~inside] = snap.exact(pts[~inside], exclude, unknown)
            if np.any(inside):
                exempt = self.oids + snap.label_of(exclude)
                dist[inside] = h.checker.near.distance(pts[inside], exempt, free_near=skin, unknown=False)
            return dist

        h._snap_version += 1
        view = replace(snap, version=h._snap_version, occ=occ, unknown=unknown, exact=exact,
                       meta={**snap.meta, "ucs_r1_entry": [self.lo, self.hi], "fixture_oids": self.oids})
        view.upstream_exact = snap.exact
        self.source, self.filtered = snap, view
        return view


class ArmStrokeCheck:
    """Check robot-only self-collisions, observed arm clearance and the table along the IK chain."""

    def __init__(self, h):
        self.h = h
        self.arm = h.rm.points.group == 0
        self.pr = h.rm.points.radius[self.arm]
        self.held = (h.held,) if h.held is not None else ()
        rm, m = h.rm, h.rm.m
        self.data = mujoco.MjData(m)
        geoms = [g for b in rm.bodies for g in range(m.body_geomadr[b], m.body_geomadr[b] + m.body_geomnum[b])
                 if m.geom_contype[g] or m.geom_conaffinity[g]]
        excluded = set(map(int, m.exclude_signature))
        gripper = {b for b, n in zip(rm.bodies, rm.body_names) if n.startswith("gripper0_")}
        pairs = []
        for ga, gb in combinations(geoms, 2):
            ba, bb = sorted((int(m.geom_bodyid[ga]), int(m.geom_bodyid[gb])))
            wa, wb = int(m.body_weldid[ba]), int(m.body_weldid[bb])
            if wa == wb or wa == m.body_weldid[m.body_parentid[wb]] or wb == m.body_weldid[m.body_parentid[wa]]:
                continue
            if (ba in gripper and bb in gripper) or ((ba << 16) + bb) in excluded:
                continue
            if (m.geom_contype[ga] & m.geom_conaffinity[gb]) or (m.geom_contype[gb] & m.geom_conaffinity[ga]):
                pairs.append((ga, gb))
        self.ga, self.gb = np.array(pairs, dtype=int).reshape(-1, 2).T
        self.radii = m.geom_rbound[self.ga] + m.geom_rbound[self.gb]
        self.rejected = {"self": 0, "arm": 0, "table": 0}

    def __call__(self, q, finger, step_i, progress):
        h, data, m = self.h, self.data, self.h.rm.m
        full = h.rm.full_q(q, finger)
        data.qpos[h.rm.qpos_adr] = full[0]
        mujoco.mj_kinematics(m, data)
        near = np.linalg.norm(data.geom_xpos[self.ga] - data.geom_xpos[self.gb], axis=1) < self.radii
        for ga, gb in zip(self.ga[near], self.gb[near]):
            if mujoco.mj_geomDistance(m, data, ga, gb, .002, None) < -.0005:
                self.rejected["self"] += 1
                return False
        pts = h.rm.points_world(full, groups=[0])[0]
        if np.min(pts[:, 2] - h.table_z - .5 * self.pr) < .012:
            self.rejected["table"] += 1
            return False
        coarse = h.scene.clearance(pts, self.held, include_unknown=False) - self.pr
        near = coarse < .02
        if near.any() and np.min(h.checker.point_clearance(pts[near], self.held, unknown=False) - self.pr[near]) < .008:
            self.rejected["arm"] += 1
            return False
        return True


def _directions(h, aim, dest):
    hint = aim.get("entry") or "from_above"
    camera = h._entry_hint("from_camera_side")
    if camera is None:
        camera = np.array([-1., 0., 0.])
    down_side = camera
    if dest.part_of is not None and dest.part_of in h.objects:
        n = np.asarray(h._mount_frame(dest, h.objects[dest.part_of])["n"], float)
        if np.linalg.norm(n[:2]) > .5:
            down_side = np.r_[n[:2] / np.linalg.norm(n[:2]), 0.]
    entries = {"from_above": UP, "down_then_in": down_side, "from_camera_side": camera}
    for word in ("from_image_left", "from_image_right"):
        d = h._entry_hint(word)
        if d is not None:
            entries[word] = d
    first = hint if hint in entries else "from_above"
    order = list(dict.fromkeys([first, "from_camera_side", "down_then_in", "from_above",
                                "from_image_left", "from_image_right"]))
    for word in order:
        if word in entries:
            yield word, entries[word]
    out = entries[first] if first != "from_above" else camera
    yield "oblique", (out + UP) / np.sqrt(2.)


def plan_and_reach(h, obj, dest, st, aim):
    """Send the best whole-stroke candidates in one TRACE request; return the selected contact legs."""
    from .harness import StageFailure
    start = time.monotonic()
    R0, p0 = h.rb.eef_pose()
    finger = h._finger()
    q0 = h.rb.q()[:7]
    held = h._payload_world(R0, p0)
    center = (held[:, :2].min(0) + held[:, :2].max(0)) / 2.
    xy = np.asarray(aim["xy"], float)
    support = float(aim.get("z_top", dest.top_z) if st["relation"] in ("in", "on") else h.table_z)
    support = max(h.table_z, support)
    yaws = h._v2_yaws(held[:, :2] - center, aim.get("long_side"))
    yaws = list(dict.fromkeys(yaws + [0., np.pi, np.pi / 2, -np.pi / 2]))
    paths = list(_directions(h, aim, dest))
    fix_oids, skin = h._fixture(dest, obj)
    oids = (dest.oid,) + fix_oids
    surfaces = [h.objects[i].points for i in oids if i in h.objects and len(h.objects[i].points)]
    cloud = voxel_down(np.concatenate([*surfaces, skin]), .008)
    tree = cKDTree(cloud) if len(cloud) else None
    L, _, _ = h._hand_local(finger)
    hand = voxel_down(L, .012)
    payload = voxel_down(h.checker.attached.pts_site, .012)
    tool = np.concatenate([hand, payload])
    arm = ArmStrokeCheck(h)
    sampler = WholeStrokeSampler(h.rm, collision_fn=arm)
    candidates = []
    requested = aim.get("entry") or "from_above"
    proposals = [(w, direction, yaw) for yaw in yaws for w, direction in paths]
    # Try multiple wrist orientations for the requested mouth before spending the budget on other sides.
    proposals.sort(key=lambda p: yaws.index(p[2]) + (0 if p[0] == requested else 1.5 + .2 *
                                                       next(i for i, path in enumerate(paths) if path[0] == p[0])))
    for word, direction, yaw in proposals:
        if time.monotonic() - start > 20. or len(candidates) >= 10:
            break
        Rz = rot_z(yaw)
        rotation = Rz @ R0
        rest = np.r_[xy + Rz[:2, :2] @ (p0[:2] - center), support + .002 + p0[2] - held[:, 2].min()]
        if word in ("from_above", "oblique"):
            slide, lift = .075, 0.
        else:
            # Begin outside the observed front of this compartment with room for the near half of the object.
            forward = (dest.points[:, :2] - xy) @ direction[:2] if len(dest.points) else [0.07]
            radius = float(np.max(np.abs((held[:, :2] - center) @ (Rz[:2, :2].T @ direction[:2]))))
            slide = float(np.clip(np.percentile(forward, 94) + radius + .012, .075, .20))
            lift = .008 if word == "down_then_in" else 0.
        found = sampler.sample_cavity_or_overhang_insert(
            rest, [rotation], [direction], finger, q0, slide_len=slide, lift_clear=lift, max_found=1,
            use_direction_z=True, handoff_axis=-UP if word == "down_then_in" else None,
            standoffs=(.055,) if word == "down_then_in" else (.035,))
        if not found:
            continue
        cand = found[0]
        # Contacts along the entire corridor affect rank only, including the payload and both fingertips.
        waypoints = [cand.p_contact, rest]
        offsets = tool @ rotation.T
        clearance = .08
        overlap = 0.
        if tree is not None:
            corridor = np.vstack([np.linspace(cand.p_handoff, cand.p_contact, 4),
                                  np.linspace(cand.p_contact, rest, 7)[1:]])
            swept = (corridor[:, None] + offsets).reshape(-1, 3)
            d = tree.query(swept, distance_upper_bound=.08)[0]
            clearance = float(np.minimum(d, .08).min())
            overlap = float(np.mean(d < .009))
        score = .15 * cand.score + 2. * clearance - 4. * overlap
        score += .35 * (word == requested) - .02 * yaws.index(yaw)
        candidates.append((score, word, cand, waypoints, clearance, overlap))

    candidates.sort(key=lambda row: -row[0])
    candidates = candidates[:6]
    h.log("r1_place_candidates", requested=requested, xy=xy, support_z=support, arm_rejected=arm.rejected,
          seconds=round(time.monotonic() - start, 2), candidates=[
              {"entry": word, "score": score, "standoff": cand.p_handoff, "waypoints": waypoints,
               "surface_distance_m": clearance, "near_surface_share": overlap,
               "joint_margin_rad": cand.min_limit_margin_rad}
              for score, word, cand, waypoints, clearance, overlap in candidates])
    if not candidates:
        h.last_move = {"tag": "ucs_r1_standoff", "status": "no_whole_stroke_arm_chain", "rejected": arm.rejected}
        return None
    ent = entity_names(h).get(dest.oid)
    ends = []
    swept = []
    for k, (_, word, c, waypoints, _, _) in enumerate(candidates):
        end = EndCandidate(c.R_contact, c.p_contact, q=c.q_handoff, approach=c.approach,
                           standoff=float(np.linalg.norm(c.p_contact - c.p_handoff)), entity=ent)
        end.k = k
        ends.append(end)
        poses = np.array([c.p_handoff, *waypoints])
        swept.append((poses[:, None, :] + tool @ c.R_contact.T).reshape(-1, 3))
    swept = np.concatenate(swept)
    h._r1_entry_region = EntryRegion(oids, skin, swept.min(0) - .025, swept.max(0) + .025)
    try:
        motion = h.tm.move(ends, "ucs_r1_standoff", grip=0., finger=finger, entity=ent, keep_ends=len(ends))
    finally:
        h._r1_entry_region = None
    if motion is not None and motion.status == "dropped":
        raise StageFailure("dropped_in_transit")
    if motion is None or motion.status != "done" or h.tm.last_end is None:
        return None
    _, word, selected, points, _, _ = candidates[h.tm.last_end.k]
    return {"rotation": selected.R_contact, "waypoints": points, "support_z": support, "entry": word}
