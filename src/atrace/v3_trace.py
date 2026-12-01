"""Execute Astra's world-frame fragments with measured RGB-D, TRACE and compliant OSC."""
from collections import deque
from copy import copy
from dataclasses import replace
from itertools import groupby

import mujoco
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
from scipy.sparse.csgraph import connected_components
from traceplan.contract import EndCandidate

from .body import JOINT_SLACK
from .geometry import rot_err, rotvec_to_mat
from .harness import StageFailure
from .motion import Attached, Checker
from .perception import OCC, UNKNOWN, ObjectModel, hull_surface_samples, mask_points, project_mask, voxel_down
from .sim_iface import HEAD_CAMERA, WRIST_CAMERA
from .snapshot import build_snapshot
from .tracemotion import TraceMotion
from .ucs_r1_placement import ArmStrokeCheck


class _BoxChecker(Checker):
    boxes = ()

    def point_clearance(self, P, *args, **kw):
        dist = super().point_clearance(P, *args, **kw)
        for lo, hi in self.boxes:
            delta = np.maximum(lo - P, P - hi)
            box_dist = np.linalg.norm(delta.clip(min=0), axis=-1) + np.minimum(delta.max(axis=-1), 0)
            dist = np.minimum(dist, box_dist)
        return dist


class _V3Transit(TraceMotion):
    def _snapshot(self, tag):
        ck = self.h.checker
        snap = build_snapshot(self.h, version_key=self.h.motion_v3.box_revision)
        if not ck.boxes:
            return snap
        occ, labels = snap.occ.copy(), snap.labels.copy()
        for lo, hi in ck.boxes:
            a = np.maximum(self.h.scene.index(lo), 0)
            b = np.minimum(self.h.scene.index(hi) + 1, snap.shape)
            if np.all(a < b):
                region = tuple(slice(i, j) for i, j in zip(a, b))
                occ[region], labels[region] = True, 0
        return replace(snap, occ=occ, labels=labels, unknown=snap.unknown & ~occ)

    def look_unseen(self, at, approach=None):
        return False    # Astra owns every camera motion

    def look(self, snap, look_at):
        return False

    def execute(self, req, resp, snap, grip, finger):
        result = super().execute(req, resp, snap, grip, finger)
        if result.status != "done":
            raise StageFailure(result.status, request=req.request_id, detail=result.info)
        return result


class V3Motion:
    def __init__(self, harness, bridge):
        h = self.h = harness
        self.rb, self.bridge = h.rb, bridge
        self.gripper_command = "close" if self.rb.grip_cmd > 0 else "open"
        self.grasp_name = self.close_pose = self.gap_floor = None
        self.gaps = deque(maxlen=5)
        self.frames, self.box_revision = (), 0
        self._obstacle_stop = None
        self._held_radius = .12
        h.motion_v3 = self
        h.checker = h.planner.ck = _BoxChecker(h.rm, h.scene, h.objects)
        tm = h.tm
        h.tm = _V3Transit(h, tm.mode, tm.svc_cfg["device"], tm.budget_ms, tm.log_dir, tm.cfg)
        h.tm.true_scene_hook = tm.true_scene_hook
        # Contact tests millimetre-scale gaps on the arm as well as the palm.
        # Keep a separate surface sampler so transit geometry and certificates are unchanged.
        self._contact_model = copy(h.rm)
        self._contact_model.points = h.rm._collision_points(.008, .008, .004)
        self.self_guard = ArmStrokeCheck(h)
        h._drop_check = self._transit_grip

    def observe(self, head, wrist):
        if self.frames and self.frames[0].step == head.step:
            return
        h = self.h
        self.frames = (head, wrist)
        att = h.checker.attached
        if h.held is not None and att is not None:
            q = head.q
            R_obs, p_obs = h.rm.site_pose(q[None])
            R0, p0 = R_obs[0], p_obs[0]
            opening = float(q[7] - q[8] + 2 * (h.gripper_geom["pad_inner_open"] - .04))
            live_pts = self._pad_component(R0, p0, opening, max_radius=self._held_radius)
            if len(live_pts) >= 8 and live_pts[:, 2].min() > h.table_z + .025:
                live_local = (live_pts - p0) @ R0
                # Check any growth beyond the previous envelope against the pre-integration scene.
                lo, hi = att.pts_site.min(0) - .025, att.pts_site.max(0) + .025
                outside = np.any((live_local < lo) | (live_local > hi), axis=1)
                if not outside.any() or np.all(Checker.point_clearance(
                        h.checker, live_pts[outside], exclude=(h.held,), unknown=False) >= .020):
                    if abs(opening - h.held_width) >= .0015 and len(live_local) >= 16:
                        base_local = live_local
                        h.held_width = opening
                    else:
                        base_local = voxel_down(np.concatenate([att.model_site, live_local]), .004)
                        c_pad = np.array([0., 0., np.mean(h.gripper_geom["pad_z"])])
                        base_local = base_local[np.linalg.norm(base_local - c_pad, axis=1) <= self._held_radius]
                    shape = voxel_down(np.concatenate([base_local, hull_surface_samples(base_local)]), .005)
                    att = h.checker.attached = Attached(h.held, shape, float(base_local[:, 2].min()),
                                                       base_local, att.up_site)
            S = att.pts_site
            att_world = p0 + S @ R0.T
            if h.held in h.objects:
                h.objects[h.held].set_points(att_world)
            for fr in self.frames:
                fr.meta["held_mask"] = ndimage.binary_fill_holes(project_mask(fr, att_world, radius_px=5))
                fr.meta["held_box"] = (R0.copy(), p0.copy(), S.min(0) - .015, S.max(0) + .015)
        for fr in self.frames:
            h.scene.integrate(fr, extra_mask=fr.meta.get("held_mask"), robot_shadow_free=h.shadow_rule(fr),
                              held_box=fr.meta.get("held_box"))
        h._remember_free()
        h.carve_robot()
        h._clear_held_ghost(margin=.015)
        h._clear_vacated()
        h._recall_free()
        h.scene.finalize()
        h._rec("on_map", "v3_rgbd")

    def _refresh(self):
        if not self.frames or self.frames[0].step != self.rb.steps:
            self.observe(self.h.capture(HEAD_CAMERA), self.h.capture(WRIST_CAMERA))

    def set_obstacles(self, snapshot):
        if snapshot is None:
            return
        pad = snapshot["clearance_m"]
        self.h.checker.boxes = [(np.asarray(b["lower_xyz_m"]) - pad, np.asarray(b["upper_xyz_m"]) + pad)
                                for b in snapshot["avoid_boxes"]]
        self.box_revision += 1

    def _payload_world(self):
        att = self.h.checker.attached
        if att is not None:
            R, p = self.rb.eef_pose()
            return p + att.pts_site @ R.T

    def _object_points(self, name, refs, holding=False):
        """Choose the named observed mask nearest the requested hand/pose in each camera."""
        clouds = []
        for fr in self.frames:
            nearest = None
            if name:
                for mask, score in self.h.seg.detect(fr.rgb, name):
                    pts = voxel_down(mask_points(fr, mask, erode=1), .004)
                    if len(pts) < 3:
                        continue
                    tree = cKDTree(pts)
                    distance = float(tree.query(refs)[0].min())
                    if holding and distance > .04:
                        continue
                    if nearest is None or (distance, -score) < nearest[:2]:
                        nearest = (distance, -score, pts)
            if nearest is not None:
                clouds.append(nearest[2])
        if clouds:
            return voxel_down(np.concatenate(clouds), .004)
        return np.empty((0, 3))

    def _pad_component(self, R, p, opening, max_radius=.15):
        """Measured connected surface through the calibrated pads in the captured views."""
        geom = self.h.gripper_geom
        candidates = voxel_down(np.concatenate([fr.backproject(~fr.robot_mask, 2)[0] for fr in self.frames]), .004)
        local = (candidates - p) @ R
        c_pad = np.array([0., 0., np.mean(geom["pad_z"])])
        visible = (candidates[:, 2] > self.h.table_z + .003) & (np.linalg.norm(local - c_pad, axis=1) < max_radius)
        candidates, local = candidates[visible], local[visible]
        seed = ((np.abs(local[:, 0]) <= .5 * opening + .006) &
                (np.abs(local[:, 1]) < geom["pad_y"] + .006) &
                (local[:, 2] >= geom["pad_z"][0] - .006) & (local[:, 2] <= geom["pad_z"][1] + .006))
        if seed.any():
            tree = cKDTree(candidates)
            _, labels = connected_components(tree.sparse_distance_matrix(tree, .008, output_type='coo_matrix'))
            return candidates[labels == np.bincount(labels[seed]).argmax()]
        return np.empty((0, 3))

    def _attach(self, name):
        if self.gripper_command != "close" or self.h.held is not None:
            return True
        if len(self.gaps) < 5 or min(self.gaps) <= .002 or np.ptp(self.gaps) > .0006:
            return self.gap_floor is None and self.rb.finger_opening() <= .002
        h, (R, p) = self.h, self.rb.eef_pose()
        name = self.grasp_name or name
        pts = self._object_points(name, np.array([p]), holding=True)
        source = "SAM"
        if not len(pts):
            pts = self._pad_component(R, p, self.rb.finger_opening())
            source = "RGBD_pad_component"
        if len(pts) < 3:
            return False
        name = name or "held object"
        local = (pts - p) @ R
        c_pad = np.array([0., 0., np.mean(h.gripper_geom["pad_z"])])
        self._held_radius = float(np.clip(np.linalg.norm(local - c_pad, axis=1).max() + .025, .06, .16))
        shape = voxel_down(np.concatenate([local, hull_surface_samples(local)]), .005)
        obj = ObjectModel(1, name, name, "payload", float(pts[:, 2].min()), held=True)
        obj.set_points(pts)
        h.held, h.held_width, h.objects[1], h.id_map[name] = 1, self.rb.finger_opening(), obj, 1
        h.checker.attached = Attached(1, shape, float(local[:, 2].min()), local, R[2].copy())
        # Attachment can be recognized after a contact lift. Reconstruct where the load stood at close.
        Rc, pc = self.close_pose if self.close_pose is not None else (R, p)
        origin = pc + local @ Rc.T
        lo, hi = origin.min(0) - .015, origin.max(0) + .015
        lo[2] = max(lo[2], h.table_z + .005)
        h._vacated = [(obj.oid, lo, hi)]
        h._clear_vacated()
        h._clear_held_ghost()
        h.log("v3_attached", object=name, source=source, points=len(pts), gap_mm=1e3 * h.held_width)
        return True

    def _detach(self):
        h = self.h
        if h.held is not None:
            h._forget_free(self._payload_world())
            h._vacated = []  # fresh RGB-D may show the load back at its origin
            obj = h.objects.pop(h.held)
            h.id_map.pop(obj.name, None)
            h.log("v3_detached", object=obj.name)
        h.held = h.held_width = h.checker.attached = self.gap_floor = None
        self._held_radius = .12

    def _transit_grip(self, robot):
        if reason := self._gap_event(robot.finger_opening()):
            raise StageFailure(reason, measured_gap_mm=1000 * robot.finger_opening())
        return False

    def _gap_event(self, gap):
        self.gaps.append(gap)
        if self.gap_floor is not None:
            if gap <= .002 or gap >= self.gap_floor + .006:
                self._detach()
                return "grip_lost" if gap <= .002 else "gap_rise"
            self.gap_floor = min(self.gap_floor, gap)

    def _self_collision(self):
        rm, guard = self.h.rm, self.self_guard
        data = guard.data
        data.qpos[rm.qpos_adr] = self.rb.q()
        mujoco.mj_kinematics(rm.m, data)
        near = np.linalg.norm(data.geom_xpos[guard.ga] - data.geom_xpos[guard.gb], axis=1) < guard.radii
        for ga, gb in zip(guard.ga[near], guard.gb[near]):
            if mujoco.mj_geomDistance(rm.m, data, ga, gb, .002, None) < -.0005:
                return "robot_self_collision"

    def _contact_checker(self):
        # A private view scopes the base checker's near-field exemption to this segment.
        h = self.h
        checker = copy(h.checker)
        checker.free_near = None
        if h.held is None and self.gripper_command == "close" and self.rb.finger_opening() > .002 and self.frames:
            q = self.frames[0].q
            R, p = h.rm.site_pose(q[None])
            pad_offset = h.gripper_geom["pad_inner_open"] - .04
            pts = self._pad_component(R[0], p[0], q[7] - q[8] + 2 * pad_offset)
            if len(pts):
                checker.free_near = [(pts, .008, True)]
        return checker

    def _contact_clearances(self, checker, exclude, q, finger):
        rm, scene = self._contact_model, self.h.scene
        W = rm.points_world(rm.full_q(q, finger), groups=(0, 1))[0]
        groups = rm.points.group[rm.points.group < 2]
        distances = Checker.point_clearance(checker, W, exclude, unknown=False)
        # Outside the map the transit ESDF returns its workspace boundary. Contact only checks
        # observed obstacles, including geometry within reach across the edge of the grid.
        outside = ~scene.inside(scene.index(W))
        if outside.any():
            distances[outside] = checker.near.distance(W[outside], exclude, free_near=checker.free_near, unknown=False)
        rows = {}
        for group, name in enumerate(("arm", "palm")):
            idx = np.flatnonzero(groups == group)
            k = idx[distances[idx].argmin()]
            rows[name] = (distances[k], W[k], (.005, .003)[group])
            if scene.table_z is not None:
                k = idx[W[idx, 2].argmin()]
                rows["plane_" + name] = (W[k, 2] - scene.table_z, W[k], (.008, .005)[group])
        return rows

    def _contact_obstacle(self, checker, exclude, measured, initial, previous, p):
        for body, (clearance, point, threshold) in measured.items():
            if clearance >= threshold or clearance >= min(initial[body][0], previous[body][0]) - .0005:
                continue
            if body.startswith("plane_"):
                witness = np.r_[point[:2], self.h.scene.table_z]
            else:
                # Use the same filtered surface and cube trees as the distance check.
                cloud, cubes, centers, res, _ = checker.near._structs(exclude, None, checker.free_near, False)
                choices = []
                if cloud is not None:
                    d, i = cloud.query(point)
                    choices.append((d - checker.near.SAMPLING, cloud.data[i]))
                if cubes is not None:
                    _, idx = cubes.query(point, k=min(6, len(centers)))
                    c = centers[np.atleast_1d(idx)]
                    closest = np.clip(point, c - res / 2, c + res / 2)
                    ds = np.linalg.norm(closest - point, axis=1)
                    i = ds.argmin()
                    choices.append((ds[i], closest[i]))
                witness = min(choices, key=lambda choice: choice[0])[1]
            sep = point - witness
            sep_norm = float(np.linalg.norm(sep))
            escape = sep / sep_norm if sep_norm > 1e-9 else np.array([0., 0., 1.])
            return {"body": body, "clearance_m": round(float(clearance), 4),
                    "body_point_xyz_m": np.round(point, 4).tolist(),
                    "obstacle_xyz_m": np.round(witness, 4).tolist(), "actual_xyz_m": np.round(p, 4).tolist(),
                    "escape_unit_xyz": np.round(escape, 3).tolist()}

    @staticmethod
    def _coast_baseline(predicted, coast, previous):
        return {body: (min(previous[body], coast[body], key=lambda row: row[0])
                       if sample[0] > coast[body][0] + .0001 else previous[body])
                for body, sample in predicted.items()}

    def _recovery_step(self, displacement, body, predict, q_zero, finger, checker, exclude,
                       limits, prev_gap, zero_gap, initial, previous, at):
        """Project a blocked recovery command along the local clearance gradient within both rate limits."""
        scale = np.array([.005] * 3 + [.025] * 3)

        def bound(x):
            return np.r_[x[:3] / max(1., np.linalg.norm(x[:3])), x[3:] / max(1., np.linalg.norm(x[3:]))]

        def sample(x):
            q = predict(scale * x)
            return q, self._contact_clearances(checker, exclude, q, finger)

        target = displacement / scale
        nominal = bound(target)
        coast = self._contact_clearances(checker, exclude, q_zero, finger)
        gradient = np.array([(sample(nominal + d)[1][body][0] - sample(nominal - d)[1][body][0]) / .06
                             for d in .03 * np.eye(6)])
        direction = gradient / max(np.linalg.norm(gradient), 1e-12)
        fallback = None
        for length in (.125, .25, .5, .75, 1., 1.5, 2.):
            x = bound(nominal + length * direction)
            if x @ target <= 0:
                continue
            q, sensed = sample(x)
            gap = np.minimum(q - limits[:, 0], limits[:, 1] - q)
            baseline = np.where(gap > zero_gap + 1e-5, np.minimum(prev_gap, zero_gap), prev_gap)
            if gap.min() <= 0. or ((gap < .010) & (gap < baseline - 1e-5)).any():
                continue
            reference = self._coast_baseline(sensed, coast, previous)
            if self._contact_obstacle(checker, exclude, sensed, initial, reference, at):
                continue
            if sensed[body][0] >= min(coast[body][0] + .00035, sensed[body][2]):
                return scale * x, q
            if fallback is None:
                fallback = scale * x, q
        return fallback

    def _contact_predictor(self, q, posture):
        cm = self.h.cm
        cached = getattr(self, "_coupling_cache", None)
        A, J = cached[1] if (cached is not None and np.array_equal(cached[0], q)) else cm.coupling(q)
        qd = self.rb.joint_vel()[:7]
        # The mass-weighted inverse and its complementary projector match the OSC.
        MinvJT = np.linalg.solve(cm.rm.mass_matrix(q), J.T)
        inverse = MinvJT @ np.linalg.pinv(J @ MinvJT, hermitian=True)
        null = np.eye(7) - inverse @ J
        # Exact displacement of the critically damped posture loop over a held command.
        wdt = np.sqrt(cm.kp_null) * cm.dt
        decay = np.exp(-wdt)
        null_step = (1 - (1 + wdt) * decay) * (posture - q[:7]) + cm.dt * decay * qd

        def predict(displacement):
            error, _ = cm.predict(A, -displacement, J @ qd)
            return q[:7] + inverse @ (displacement + error) + null @ null_step
        predict.posture_gain = (1 - (1 + wdt) * decay) * null
        return predict

    def _brake_posture(self, q, limits, base, brake, predict, q_zero, moving=False):
        """Use redundant posture freedom to arrest inward drift and unload near-limit moving joints."""
        lo, hi = limits.T
        side = np.where(q - lo <= hi - q, 1., -1.)
        gap = np.minimum(q - lo, hi - q)
        step = np.where(brake, np.where(side > 0, hi - .15, lo + .15), base)
        gain = predict.posture_gain
        coast = q_zero + gain @ (step - base)
        inward = np.minimum(side * self.rb.joint_vel()[:7], 0.)
        # Constant-acceleration stopping distance, with the existing 1 mrad hard guard as reserve.
        dt = self.h.cm.dt
        acceleration = inward ** 2 / (2 * np.maximum(gap - .001, 1e-6))
        target = np.maximum(np.minimum(gap, .010), gap + dt * inward + .5 * dt ** 2 * acceleration)
        if moving and gap.min() >= .010 and (gap < .022).any():
            target = np.maximum(target, np.where(gap < .022, np.minimum(gap + .002, .022), .010))
        need = np.where(brake, target - np.minimum(coast - lo, hi - coast), 0.)
        j = int(np.argmax(need))
        if need[j] <= 0:
            return step
        # The seven-axis arm has one redundant direction. Project onto the most constrained
        # inward margin with minimum Euclidean posture change, saturating each reference at its box.
        g = side[j] * gain[j]
        g = np.where(brake, 0., g)
        delta = np.zeros_like(step)
        for _ in range(len(step)):
            free = ((g > 0) & (step + delta < hi - .15)) | ((g < 0) & (step + delta > lo + .15))
            grad = np.where(free, g, 0.)
            norm2 = grad @ grad
            left = need[j] - g @ delta
            if left <= 1e-9 or norm2 <= 1e-20:
                break
            delta = np.clip(delta + left / norm2 * grad, lo + .15 - step, hi - .15 - step)
        # A correction for one joint must preserve the available coast margin of other joints.
        change = gain @ delta
        room = np.where(change < 0, coast - lo, hi - coast) - np.minimum(gap, .010)
        ratio = np.divide(np.maximum(room, 0.), np.abs(change), out=np.ones(7), where=np.abs(change) > 1e-12)
        ratio[j] = 1.
        return step + min(1., ratio.min()) * delta

    def _contact(self, candidate, Rg, pg, name):
        rb, skill = self.rb, candidate["skill"]
        if skill == "set_gripper":
            self.gripper_command = candidate["gripper"]
            self.gaps.clear()
            if self.gripper_command == "open":
                self._detach()
                self.grasp_name = self.close_pose = None
            elif self.gap_floor is None:
                self.grasp_name, self.close_pose = name, rb.eef_pose()
        grip = 1. if self.gripper_command == "close" else -1.
        start, errors, stable = rb.steps, deque(maxlen=18), 0
        entry_R, entry_p = rb.eef_pose()
        chord = pg - entry_p
        chord_len = float(np.linalg.norm(chord))
        direction = chord / max(chord_len, 1e-12)
        p_set = entry_p.copy()
        reversing = False
        contact_steps = 0
        force, _ = rb.wrench()
        force0 = force.copy()
        limits = self.h.rm.limits[:7]
        moving = skill not in ("wait", "set_gripper")
        last_stop, self._obstacle_stop = self._obstacle_stop, None
        emergency_braking = False
        nearing_pinned = 0

        def joint_preview(predict, q_zero, zero_gap):
            scale = nominal_fraction
            q_pred = predict(scale * displacement)
            pred_gap = np.minimum(q_pred - limits[:, 0], limits[:, 1] - q_pred)
            nearing = (prev_gap >= .010) & (pred_gap < .008)
            pinned_joint = None
            if nearing.any():
                # Inertia can move a joint even when the Cartesian command is scaled to zero.
                dq = q_pred - q_zero
                bound = np.where(dq < 0, limits[:, 0] + .010, limits[:, 1] - .010)
                ratio = np.divide(bound - q_zero, dq, out=np.zeros(7), where=np.abs(dq) > 1e-12)
                scale *= np.clip(ratio[nearing].min(), 0., 1.)
                q_pred = predict(scale * displacement)
                pred_gap = np.minimum(q_pred - limits[:, 0], limits[:, 1] - q_pred)
                if moving and scale * (ep + .05 * er) < .0002:
                    pinned_joint = int(np.flatnonzero(nearing)[np.argmin(ratio[nearing])])
            joint_baseline = np.where(pred_gap > zero_gap + 1e-5, np.minimum(prev_gap, zero_gap), prev_gap)
            blocked = (pred_gap < .010) & (pred_gap < joint_baseline - 1e-5)
            return scale, q_pred, pred_gap, blocked, pinned_joint

        def joint_stop(j, pred_gap):
            return False, "joint_limit", {"joint": j + 1, "q": round(float(q_before[j]), 4),
                                          "margin_rad": round(float(prev_gap[j]), 4),
                                          "predicted_margin_rad": round(float(pred_gap[j]), 4)}
        if moving:
            def remaining(R, p):
                return np.r_[(pg - p) / .005, rot_err(Rg, R) / .1]

            reversing = last_stop is not None and last_stop[0] == start and remaining(entry_R, entry_p) @ last_stop[1] < 0
            checker = self._contact_checker()
            exclude = (self.h.held,) if self.h.held is not None else ()
            q = rb.q()
            finger = float(np.clip((q[7] - q[8]) / 2, 0., .04))
            initial = previous = self._contact_clearances(checker, exclude, q[:7], finger)

            def check_obstacle(at, q_pred, q_zero, q_measured=None, baseline=None):
                nonlocal checker, initial, previous
                while True:
                    if baseline is None:
                        predicted = self._contact_clearances(checker, exclude, q_pred, finger)
                        coast = self._contact_clearances(checker, exclude, q_zero, finger)
                        baseline = self._coast_baseline(predicted, coast, previous)
                    observed = (predicted if q_measured is None else
                                self._contact_clearances(checker, exclude, q_measured, finger))
                    detail = self._contact_obstacle(checker, exclude, observed, initial, baseline, at)
                    if not detail or (self.frames and self.frames[0].step == rb.steps):
                        return detail, observed, baseline
                    # A moving surface may have vacated its last observed position.
                    self._refresh()
                    checker = self._contact_checker()
                    previous = self._contact_clearances(checker, exclude, q_before, finger)
                    initial = {body: min(initial[body], row, key=lambda r: r[0]) for body, row in previous.items()}
                    baseline = None
        if why := self._self_collision():
            return False, why, {}
        while True:
            R, p = rb.eef_pose()
            dp, dr = pg - p, rot_err(Rg, R)
            ep, er = np.linalg.norm(dp), np.linalg.norm(dr)
            q_full = rb.q()
            pose_singular = False
            coupling_sv, jac_sv = 1., 1.
            vr_norm, g_p = 0., 0.
            er_par, er_perp = float(er), float(er)
            if moving and hasattr(self.h.cm, "coupling"):
                A_cur, J_cur = self.h.cm.coupling(q_full)
                self._coupling_cache = (q_full.copy(), (A_cur, J_cur))
                M_pos = np.eye(3) - A_cur[:3, 3:] @ A_cur[3:, :3]
                _, s_m, vt_m = np.linalg.svd(M_pos)
                coupling_sv, w_p = float(s_m[-1]), vt_m[-1]
                pos_sv = float(np.linalg.svd(J_cur[:3], compute_uv=False)[-1])
                jac_sv = float(np.linalg.svd(J_cur, compute_uv=False)[-1])
                pose_singular = (not reversing) and coupling_sv < .05 and pos_sv > .05
                if pose_singular:
                    v_r = A_cur[3:, :3] @ w_p
                    vr_norm = float(np.linalg.norm(v_r))
                    g_p = float(w_p @ (A_cur[:3, 3:] @ v_r))
                    if vr_norm > 1e-6:
                        v_r_hat = v_r / vr_norm
                        er_par = abs(float(dr @ v_r_hat))
                        er_perp = float(np.linalg.norm(dr - (dr @ v_r_hat) * v_r_hat))
            df = force - force0
            f_ext = float(np.linalg.norm(df))
            if moving and chord_len >= .010 and 1.5 <= f_ext <= 18.:
                contact_steps += 1
            else:
                contact_steps = 0
            e_along = float(dp @ direction)
            e_lat = float(np.linalg.norm(dp - e_along * direction))
            constrained = contact_steps >= 2
            free_arrived = ep <= .002 and er <= .04
            singular_free_arrived = (pose_singular and vr_norm > 1e-6 and ep <= .002
                                     and er_perp <= .04 and er_par <= .65)
            constrained_arrived = (constrained and abs(e_along) <= .002
                                   and e_lat <= min(.020, .35 * chord_len)
                                   and (er <= .08 or (pose_singular and vr_norm > 1e-6
                                                      and er_perp <= .08 and er_par <= .75)))
            n = rb.steps - start
            stable = stable + 1 if free_arrived or singular_free_arrived or constrained_arrived else 0
            if skill == "wait" and n >= candidate["max_steps"]:
                return True, "wait_elapsed", {}
            if skill == "set_gripper" and n >= (12 if grip > 0 else 8):
                gap_stable = len(self.gaps) == 5 and np.ptp(self.gaps) <= .0006
                if gap_stable and stable >= 2:
                    if grip > 0 and min(self.gaps) > .002:
                        self.gap_floor = min(self.gaps)
                    return True, "stable_gap", {}
                # A slow but still opening/closing servo keeps the queue; an obstructed hold can stall.
                if gap_stable and stable == 0:
                    errors.append(ep + .05 * er)
                    if len(errors) == errors.maxlen and errors[0] - min(errors) < .0008:
                        return False, "segment_stall", {"position_error_m": ep, "orientation_error_rad": er}
                else:
                    errors.clear()
            if moving:
                info = {"position_error_m": float(ep), "orientation_error_rad": float(er)}
                if stable >= 2:
                    if constrained_arrived and not (free_arrived or singular_free_arrived):
                        info["lateral_deflection_m"] = round(e_lat, 4)
                    if er > (.08 if constrained else .04):
                        info["singularity_relaxed_rad"] = round(er_par, 4)
                    return True, "arrived", info
                er_stall = er_perp if (pose_singular and vr_norm > 1e-6) else er
                errors.append((max(0., e_along) + .25 * e_lat if constrained else ep) + .05 * er_stall)
                if len(errors) == errors.maxlen and errors[0] - min(errors) < .0008:
                    self._obstacle_stop = rb.steps, remaining(R, p)
                    reason = "segment_stall"
                    if coupling_sv < .02 or jac_sv < .015:
                        reason = "kinematic_reach_limit"
                        info.update(jacobian_sigma_min=round(jac_sv, 5), coupling_min_sv=round(coupling_sv, 5))
                    return False, reason, dict(info, entry_xyz_m=entry_p.tolist(),
                        target_xyz_m=pg.tolist(), actual_xyz_m=p.tolist(),
                        progress_along_target_m=float((p - entry_p) @ direction),
                        force_change_world_N=df.tolist())
            q_before = q_full[:7]
            prev_gap = np.minimum(q_before - limits[:, 0], limits[:, 1] - q_before)
            posture_base = np.clip(rb.posture, limits[:, 0] + .15, limits[:, 1] - .15)
            posture_step = posture_base
            predict = self._contact_predictor(q_full, posture_base)
            q_zero = predict(np.zeros(6))
            zero_gap = np.minimum(q_zero - limits[:, 0], limits[:, 1] - q_zero)
            brake = (prev_gap < .04) | (zero_gap < .015)
            if brake.any():
                emergency_braking |= bool(((prev_gap < .010) & (zero_gap < 0.)).any())
                base_predict, base_zero = predict, q_zero
                posture_step = self._brake_posture(q_before, limits, posture_base, brake, base_predict, base_zero,
                                                   moving=moving)
                predict = self._contact_predictor(q_full, posture_step)
                q_zero = predict(np.zeros(6))
                zero_gap = np.minimum(q_zero - limits[:, 0], limits[:, 1] - q_zero)
            rot_cap = .025 if prev_gap.min() < .04 else .1
            if constrained:
                dp_rem = pg - p_set
                step_scale = min(1., .005 / max(np.linalg.norm(dp_rem), 1e-10))
                p_set = p_set + step_scale * dp_rem
                lead = p_set - p
                lead_along = (lead @ direction) * direction
                lead_perp = lead - lead_along
                lead = lead_along + lead_perp * min(1., .004 / max(np.linalg.norm(lead_perp), 1e-10))
                min_obs = min(previous["arm"][0], previous["palm"][0])
                pos_leash = (.005 if (min_obs < .012 or prev_gap.min() < .030)
                             else min(.009, .005 + .001 * (contact_steps - 1)))
                disp_p = lead * min(1., pos_leash / max(np.linalg.norm(lead), 1e-10))
                p_set = p + disp_p
                rot_lim = .04 if f_ext >= 3.0 else rot_cap
                rot_scale = min(1., .005 / max(ep, 1e-10), rot_lim / max(er, 1e-10))
                disp_r = rot_scale * dr
                displacement = np.r_[disp_p, disp_r]
                fraction = 1.
            else:
                fraction = min(1., .005 / max(ep, 1e-10), rot_cap / max(er, 1e-10))
                displacement = np.r_[dp, dr]
                p_set = p.copy()
            if pose_singular and g_p > .2:
                cmd_0 = fraction * displacement
                cmd_p, cmd_r = cmd_0[:3], cmd_0[3:]
                opposing = float(w_p @ (A_cur[:3, 3:] @ cmd_r))
                if ep <= .003 or (w_p @ cmd_p) * opposing < 0:
                    alpha = np.clip(1. - coupling_sv / .05, 0., 1.)
                    cmd_r = cmd_r - alpha * (opposing / g_p) * v_r
                    displacement = np.r_[cmd_p, cmd_r]
                    fraction = 1.
            nominal_fraction = fraction
            fraction, q_pred, pred_gap, blocked, pinned = joint_preview(predict, q_zero, zero_gap)
            if moving and blocked.any():
                j = int(np.argmin(np.where(blocked, pred_gap, np.inf)))
                return joint_stop(j, pred_gap)
            command = fraction * displacement
            if moving:
                finger = float(np.clip((q_full[7] - q_full[8]) / 2, 0., .04))
                detail, _, baseline = check_obstacle(p, q_pred, q_zero)
                if detail and brake.any():
                    legacy_step = self._brake_posture(q_before, limits, posture_base, brake, base_predict, base_zero)
                    if not np.array_equal(posture_step, legacy_step):
                        legacy_predict = self._contact_predictor(q_full, legacy_step)
                        legacy_zero = legacy_predict(np.zeros(6))
                        legacy_gap = np.minimum(legacy_zero - limits[:, 0], limits[:, 1] - legacy_zero)
                        scale, q_trial, trial_gap, blocked, trial_pin = joint_preview(legacy_predict, legacy_zero, legacy_gap)
                        if not blocked.any() and trial_gap.min() > 0.:
                            trial_hit, _, trial_baseline = check_obstacle(p, q_trial, legacy_zero)
                            if not trial_hit:
                                posture_step, predict, q_zero, zero_gap = legacy_step, legacy_predict, legacy_zero, legacy_gap
                                fraction, q_pred, pred_gap, pinned = scale, q_trial, trial_gap, trial_pin
                                command, detail, baseline = fraction * displacement, trial_hit, trial_baseline
                if detail and (reversing or (emergency_braking and brake.any())) and fraction > 0:
                    alternative = self._recovery_step(command, detail["body"], predict, q_zero, finger, checker, exclude,
                                                      limits, prev_gap, zero_gap, initial, previous, p)
                    if alternative is not None:
                        command, q_pred = alternative
                        detail, _, baseline = check_obstacle(p, q_pred, q_zero)
                        pinned = None
                if detail:
                    self._obstacle_stop = rb.steps, remaining(R, p)
                    return False, "obstacle_clearance", detail
                nearing_pinned = nearing_pinned + 1 if pinned is not None else 0
                if nearing_pinned >= 4:
                    return joint_stop(pinned, pred_gap)
                if constrained:
                    # Carry forward the equilibrium actually sent after joint scaling or recovery.
                    p_set = p + command[:3]
            try:
                rb.step(rotvec_to_mat(command[3:]) @ R, p + command[:3], grip=grip, posture=posture_step)
            finally:
                if brake.any():
                    # The OSC retains its posture reference between commands, including across skills.
                    rb.posture = posture_base
                    rb.ctrl.update_initial_joints(posture_base)
            if why := self._self_collision():
                return False, why, {}
            q_after = rb.q()[:7]
            gap = np.minimum(q_after - limits[:, 0], limits[:, 1] - q_after)
            if moving:
                blocked = (gap <= .001) | ((gap < .01) & (gap < prev_gap - 1e-5))
            else:
                blocked = (gap < 0.) | ((gap < .01) & (gap < np.minimum(prev_gap, zero_gap) - 1e-5))
            if blocked.any():
                j = int(np.argmin(np.where(blocked, gap, np.inf)))
                return False, "joint_limit", {"joint": j + 1, "q": round(float(q_after[j]), 4),
                                              "margin_rad": round(float(gap[j]), 4)}
            if moving:
                detail, measured, _ = check_obstacle(rb.eef_pose()[1], q_pred, q_zero, q_after, baseline)
                if detail:
                    self._obstacle_stop = rb.steps, remaining(*rb.eef_pose())
                    return False, "obstacle_clearance", detail
                previous = measured
            new_force, _ = rb.wrench()
            jump = np.linalg.norm(new_force - force)
            if jump > 25.:
                return False, "wrist_force_jump", {"delta_force_N": float(jump)}
            force = new_force
            if why := self._gap_event(rb.finger_opening()):
                return False, why, {}

    def _transit(self, goals, name):
        self._obstacle_stop = None
        # Closing against a load can continue to seat it while the preceding contact waypoint ends.
        # Sample at rest before certifying a transit for a possibly occupied gripper.
        if self.gripper_command == "close" and self.h.held is None and self.rb.finger_opening() > .002:
            R, p = self.rb.eef_pose()
            for _ in range(4):
                if len(self.gaps) == 5 and min(self.gaps) > .002 and np.ptp(self.gaps) <= .0006:
                    break
                ok, reason, detail = self._contact({"skill": "wait", "max_steps": 5}, R, p, self.grasp_name)
                if not ok:
                    return ok, reason, detail
            else:
                if min(self.gaps) > .002 and np.ptp(self.gaps) > .0006:
                    return False, "gripper_unsettled", {"range_mm": 1000 * np.ptp(self.gaps)}
        self._refresh()
        h, q = self.h, self.rb.q()
        if not self._attach(name):
            return False, "payload_not_visible", {}
        finger = float(np.clip((q[7] - q[8]) / 2, 0., .04))
        entity = None
        if name and h.held is None:
            # TRACE's terminal finger exemption is restricted to the measured named surface.
            pts = self._object_points(name, np.asarray([g[2] for g in goals]))
            if len(pts):
                obj = ObjectModel(2, name, name, "target", float(pts[:, 2].min()), voxel_labels=True)
                obj.set_points(pts)
                h.objects[2], h.id_map[name], entity = obj, 2, name
        ends = []
        lim = h.rm.limits[:7]
        try:
            if entity is not None:
                scene = h.scene
                prev_lab, prev_shd = scene.label.copy(), scene.shadow.copy()
                scene.propagate_label(obj, radius_vox=1)
                # Match the terminal target's solid in both grid and subvoxel queries.
                solid = (scene.state == OCC) | scene.inferred
                within = np.zeros(scene.shape, bool)
                within[solid] = obj.inside(scene.centers[solid.ravel()], tol=.01)
                scene.label[within] = obj.oid
                below = np.zeros(scene.shape[:2], bool)
                for k in reversed(range(scene.shape[2])):
                    unknown = scene.state[:, :, k] == UNKNOWN
                    below = within[:, :, k] | (below & unknown)
                    scene.shadow[:, :, k][below & unknown] = obj.oid
                scene.label[scene.inferred & (scene.shadow == obj.oid)] = obj.oid
                scene._touch()
            for index, R, p in goals:
                orientations = [R] if h.held is not None else [R, R @ np.diag([-1., -1., 1.])]
                for orient in orientations:
                    seeds = []
                    for n in (12, 32):
                        sols = h.rm.solve_ik(orient, p, q[:7], n_random=n, finger=finger)
                        if not len(sols):
                            continue
                        m = np.minimum(sols - lim[:, 0], lim[:, 1] - sols).min(1)
                        safe = sols[m >= JOINT_SLACK]
                        if len(safe):
                            seeds = [safe[0]]
                            if len(safe) > 1:
                                seeds.append(safe[np.argmax(np.linalg.norm(safe - safe[0], axis=1))])
                            break
                        if n == 32:
                            seeds = [sols[int(np.argmax(m))]]
                    for seed in seeds or [None]:
                        for slide in (0., (0., .03)):
                            end = EndCandidate(orient, p, q=seed, approach=orient[:, 2], standoff=slide, entity=entity)
                            end.v3_index = index
                            ends.append(end)
            result = h.tm.move(ends, "v3_transit", grip=self.rb.grip_cmd, finger=finger, entity=entity,
                               approach=ends[0].approach, goal_near=bool(name), keep_ends=len(ends))
            if result is None:
                return False, "no_path", {"detail": h.last_move}
            end = h.tm.last_end
            return True, "arrived", {"candidate": end.v3_index, "target_xyz_m": end.p.tolist(),
                                    "position_error_m": float(np.linalg.norm(self.rb.eef_pose()[1] - end.p))}
        except StageFailure as exc:
            return False, exc.reason, exc.info
        finally:
            if entity is not None:
                del h.objects[2], h.id_map[entity]
                scene.label[:] = prev_lab
                scene.shadow[:] = prev_shd
                scene._touch()

    def execute(self, segment):
        start = self.rb.steps
        R0, p0 = self.rb.eef_pose()
        valid = []
        for index, c in enumerate(segment["candidates"]):
            p = p0 if c["xyz_m"] is None else np.asarray(c["xyz_m"], float)
            if c["skill"] in ("move_relative", "approach"):
                p = p0 + p
            R = R0 if c["quaternion_wxyz"] is None else self.bridge.site_rotation(c["quaternion_wxyz"])
            limits = (1., 3.15) if c["profile"] == "transit" else (.08, .5)
            if np.linalg.norm(p - p0) <= limits[0] + 1e-9 and np.linalg.norm(rot_err(R, R0)) <= limits[1] + 1e-9:
                valid.append((index, c, R, p))
        ok, why, detail = False, "target_exceeds_profile_envelope", {}
        saved_stop = self._obstacle_stop
        first_stop = None
        for profile, alternatives in groupby(valid, key=lambda row: row[1]["profile"]):
            group = list(alternatives)
            if profile == "transit":
                ok, why, detail = self._transit([(i, R, p) for i, c, R, p in group], segment["object"])
            else:
                for i, c, R, p in group:
                    self._obstacle_stop = saved_stop
                    ok, why, detail = self._contact(c, R, p, segment["object"])
                    detail["candidate"] = i
                    if not ok and self.rb.steps == start and self._obstacle_stop is not None and first_stop is None:
                        first_stop = self._obstacle_stop
                    if ok or self.rb.steps != start or why == "robot_self_collision":
                        break
            if ok or self.rb.steps != start or why == "robot_self_collision":
                break
        if not ok and self.rb.steps == start and self._obstacle_stop is None and first_stop is not None:
            self._obstacle_stop = first_stop
        return dict(ok=ok, reason=why, actions=self.rb.steps - start, **detail)


def run_v3_trace(h, head, wrist):
    """Execute one native batch at a time. Only Astra can resume a suspended queue."""
    from collections import deque
    from time import monotonic

    from .llm import AstraError
    from .sim_iface import HEAD_CAMERA, WRIST_CAMERA
    from .v3_measure import measure
    from .v3_protocol import V3Protocol, ProtocolRepairError, TransitObstacleMap

    protocol = V3Protocol(h)
    motion = V3Motion(h, protocol)
    obstacles = TransitObstacleMap()
    history, tools = deque(maxlen=6), deque(maxlen=2)
    pending = []
    feedback = {"kind": "initial", "reason": "initial_observation"}
    prior_error = last_grasp = last_release = None
    while h.elapsed() < h.max_wall_s:
        if h.astra.calls:
            head, wrist = h.capture(HEAD_CAMERA), h.capture(WRIST_CAMERA)
        captured = monotonic()
        motion.observe(head, wrist)
        for item in tools:
            item["age_at_model_request_s"] = captured - item["captured_at_s"]
        context = dict(feedback=feedback, current_segment=None, queue_remaining=pending,
                       segment_history=list(history), gripper_command=motion.gripper_command,
                       obstacle_map=obstacles.snapshot(), tool_results=list(tools),
                       timing={"wall_s": h.elapsed(), "model_s": h.timing.get("model", 0.),
                               "tool_s": h.timing.get("measure", 0.)})
        started = monotonic()
        try:
            answer = protocol.request(head, wrist, context)
        except ProtocolRepairError as exc:
            feedback = {"kind": "protocol_error", "reason": str(exc), "repair": exc.evidence}
            h.log("v3_protocol_repair", feedback=feedback)
            if prior_error == str(exc):
                return "blocked"
            prior_error = str(exc)
            continue
        except AstraError as exc:
            h.log("v3_model_error", reason=str(exc), code=exc.code)
            return "call_budget" if exc.code == "budget" else "model_error"
        finally:
            h.timing["model"] = h.timing.get("model", 0.) + monotonic() - started
        prior_error = None
        queue = len(h.astra.calls)
        status = answer["status"]
        h.program = answer
        h.log("v3_contract", queue=queue, answer=answer)
        if status in ("finish", "blocked"):
            h.finished = status == "finish"
            return "finished" if h.finished else "blocked"
        if status == "measure":
            result = measure((head, wrist), answer["measurements"], head.step, h.seg, captured_at_s=captured)
            tools.append(result)
            h.timing["measure"] = h.timing.get("measure", 0.) + result["elapsed_s"]
            feedback = {"kind": "measurement_result", "reason": "requested_measurements_returned",
                        "frame_id": head.step, "status": result["status"],
                        "request_ids": [m["id"] for m in result["results"]]}
            h.log("v3_measure", queue=queue, result=result)
            continue
        obstacles.update(answer["obstacle_map"], head.step)
        motion.set_obstacles(obstacles.snapshot())
        pending = []
        for i, segment in enumerate(answer["segments"]):
            meta = {"queue": queue, "index": i, "segment": segment}
            h.log("v3_segment_start", **meta)
            result = motion.execute(segment)
            pose = protocol.measured_pose()
            gap = round(1000 * h.rb.finger_opening(), 2)
            h.log("v3_segment_end", **meta, result=result, gap_mm=gap,
                  gripper_command=motion.gripper_command, robot_pose_wxyz=pose)
            action = segment["candidates"][result.get("candidate", 0)]
            if action["gripper"] == "close":
                last_grasp = segment["object"]
            if action["gripper"] == "open":
                last_release, last_grasp = last_grasp, None
            evidence = dict(result, measured_pose_wxyz=pose, measured_gap_mm=gap)
            entry = {"step": h.rb.steps, "queue": queue, "segment_id": segment["id"],
                     "object": segment["object"], "skill": action["skill"], "profile": action["profile"],
                     "status": "succeeded" if result["ok"] else "interrupted", "reason": result["reason"],
                     "actions": result["actions"], "measured_gap_mm": gap}
            history.append(entry)
            h.ledger.append(entry)
            checkpoint = segment["checkpoint"]
            if not result["ok"] or checkpoint != "none":
                reason = result["reason"] if not result["ok"] else "visual_checkpoint"
                if reason == "visual_checkpoint":
                    obj = last_release if checkpoint == "released" else last_grasp
                    evidence.update(state=checkpoint, object=segment["checkpoint_object"] or obj,
                                    semantic_verdict="awaiting_Astra_RGB_review")
                pending = [{**{k: s[k] for k in ("id", "object", "checkpoint", "checkpoint_object")},
                            "candidates": [{k: c[k] for k in ("skill", "xyz_m", "quaternion_wxyz",
                                                              "profile", "gripper")} for c in s["candidates"]]}
                           for s in answer["segments"][i + 1:]]
                break
        else:
            reason = "batch_complete"
        feedback = {"kind": "execution_feedback", "reason": reason, "segment_id": segment["id"],
                    "evidence": evidence, "remaining_segment_ids": [s["id"] for s in pending]}
        h.log("v3_handoff", queue=queue, feedback=feedback)
    return "timeout"
