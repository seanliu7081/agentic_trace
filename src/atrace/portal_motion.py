"""Choose a free-space portal posture and let TraceMotion certify the whole transit."""
import numpy as np
from traceplan.contract import EndCandidate

from .harness import StageFailure


def portal_transit(h, R_goal, p_goal, direction=None, symmetric=False):
    q = h.rb.q()
    finger = float(np.clip((q[7] - q[8]) / 2, 0., .04))
    limits = h.rm.limits[:7]
    # Inverse joint speed needed for unit translation with orientation held fixed.
    direction = R_goal[:, 2] if direction is None else np.asarray(direction, float)
    twist = np.r_[direction / max(np.linalg.norm(direction), 1e-9), [0., 0., 0.]]
    candidates = []
    for R in ([R_goal, R_goal @ np.diag([-1., -1., 1.])] if symmetric else [R_goal]):
        solutions = h.rm.solve_ik(R, p_goal, q[:7], n_random=32, finger=finger)
        if len(solutions):
            margin = np.minimum(solutions - limits[:, 0], limits[:, 1] - solutions).min(axis=1)
            J = h.rm.jacobian(h.rm.full_q(solutions, finger))
            speed = 1. / np.maximum(np.linalg.norm(np.linalg.pinv(J) @ twist, axis=1), 1e-9)
            for i in np.argsort(-(margin * speed), kind="stable")[:2]:
                candidates.append((margin[i] * speed[i], EndCandidate(R, p_goal, q=solutions[i])))
    if not candidates:
        return {"ok": False, "reason": "no IK at requested portal and wrist orientation"}
    ends = [end for _, end in sorted(candidates, key=lambda x: -x[0])]
    try:
        result = h.tm.move(ends, "portal", grip=h.rb.grip_cmd, finger=finger, keep_ends=len(ends))
    except StageFailure as exc:
        h.rb.last_goal = h.rb.eef_pose()
        return {"ok": False, "reason": exc.reason, "stop": exc.reason, "detail": exc.info}
    if result is None:
        return {"ok": False, "reason": h.last_move.get("why", "no certified route to portal")}
    return {"ok": result.status == "done", "reason": result.status,
            "error_mm": round(1000 * float(np.linalg.norm(h.rb.eef_pose()[1] - p_goal)), 1)}
