"""Camera depth holes during candidate scoring at an articulated handoff."""
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest


@pytest.mark.parametrize("empty", [False, True])
def test_joint_view_score_preserves_pixel_correspondence_across_depth_holes(monkeypatch, empty):
    from atrace import gcp_joint
    from atrace.sim_iface import Frame
    from lrl_train.gcp_env import GCPEnv
    from lrl_train.render import View

    depth = np.ones((11, 13), np.float32)
    depth[4, 3:7] = [np.nan, np.inf, .02, 5.]
    if empty:
        depth.fill(np.nan)
    body = np.ones(depth.shape, int)
    body[1, 2], body[8, 8] = -1, 0  # background and another visible body
    k = np.array([[80., 0., 6.5], [0., 80., 5.5], [0., 0., 1.]])
    view = View("synthetic", depth, body, k, np.eye(4))
    expected_points, rc = Frame.backproject(view, mask=body == 1)
    supported = set(map(tuple, rc))
    captured = []

    def check_geometry(points, screws, normals, axis, origin, surfaces, views, gain_threshold):
        np.testing.assert_allclose(points, expected_points)
        # This sensor sees a flat plane. A normal is available only if all
        # four neighbouring depths belong to the same measured surface.
        for (row, col), normal in zip(rc, normals, strict=True):
            stencil = {(row - 1, col), (row + 1, col), (row, col - 1), (row, col + 1)}
            np.testing.assert_allclose(normal, [0., 0., float(stencil <= supported)])
        captured.append(len(points))
        return normals, np.ones(len(points), bool)

    monkeypatch.setattr(gcp_joint, "visible_normals", check_geometry)
    model = mujoco.MjModel.from_xml_string(
        '<mujoco><worldbody><body><joint type="slide"/><geom size=".02"/></body></worldbody></mujoco>'
    )
    fake_fk = SimpleNamespace(qpos_adr=[0], full_q=lambda q, opening: q[None, :],
                              site_pose=lambda chain: (None, np.zeros((len(chain), 3))))
    env = SimpleNamespace(m=model, scratch=mujoco.MjData(model), fast_rb=SimpleNamespace(model=fake_fk),
                          cameras=SimpleNamespace(render=lambda *, data: [view]), body_target=np.array([False, True]),
                          axis=np.array([0., 1., 0.]), anchor=np.array([-.5, 0., 0.]))
    candidate = SimpleNamespace(q_chain=np.array([[0.], [.01]]), p_contact=np.zeros(3))
    score = GCPEnv._joint_view_score(env, candidate, .038)
    assert score == pytest.approx(len(rc) / 150.)
    assert captured == ([] if empty else [len(rc), len(rc)])
