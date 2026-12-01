"""Privileged labels at a single state must not commit unexecuted control decisions."""
import copy
import os
import pickle
from types import SimpleNamespace

import numpy as np


def test_active_pad_side_is_stable_under_small_score_and_travel_perturbations():
    from lrl_train.gcp_teacher import GripRollout

    active = (.08, .06, (1.,))
    for epsilon in (-.001, 0., .001):
        contender = (.084 + epsilon, .063 - epsilon, (-1.,))
        assert GripRollout._prefer_active_side(1., contender, active)
        assert not GripRollout._prefer_active_side(1., contender, None)
    assert not GripRollout._prefer_active_side(1., (.10, .08, (-1.,)), active)
    assert not GripRollout._prefer_active_side(1., (.085, .09, (-1.,)), active)


def test_partially_closed_pads_must_surround_the_section_to_continue_closing():
    from lrl_train.gcp_env import GCPEnv

    env = object.__new__(GCPEnv)
    env.part = SimpleNamespace(handle_half=(.013, .020))
    env.fast_rb = SimpleNamespace(finger_opening=lambda: .018)
    env.teacher_grip_seated = False
    env.facts = dict(firm=False, left_target=True, right_target=False)
    for position in ([.010, 0., .001], [.001, 0., .023]):
        assert env._mechanism_entry_width(np.array(position), np.zeros(3), np.eye(3), .012) == .08
    env.facts["left_target"] = False
    assert env._mechanism_entry_width(np.zeros(3), np.zeros(3), np.eye(3), .012) == .08
    env.facts["left_target"] = True
    assert env._mechanism_entry_width(np.array([.001, 0., .001]), np.zeros(3), np.eye(3), .012) == 0.


def test_consecutive_student_labels_share_only_a_load_from_confirmed_pad_contact():
    from lrl_train.gcp_env import GCPEnv
    from lrl_train.gcp_teacher import TeacherQueryWorkspace

    env = object.__new__(GCPEnv)
    env.kind, env.key, env.starts, env.steps = "turn", ("turn", 10), 1, 24
    env.contract = SimpleNamespace(target_rot_rad=.9)
    env.fast_rb = SimpleNamespace(last_substep_max_pen_m=0.)
    env.facts, env.entry_ok, env.command_width = dict(firm=True, left_target=True, right_target=True), True, .012
    env.slip_lost = env.regrasped = env.teacher_release_pending = False
    env.sensed_hold = True
    env.teacher_axial_needed, env.teacher_rotary_mpc = False, None
    env.teacher_load = env.teacher_last_side_load = None
    env.teacher_load_step, env.turn_rollout = -100, None
    labels, alternates = TeacherQueryWorkspace(), TeacherQueryWorkspace()
    first = env.teacher_query_view(labels)
    proposal = (1., .012, .016, .05)
    first.teacher_load = first.teacher_last_side_load = proposal
    first.teacher_load_step = env.steps
    first.teacher_axial_needed = True
    first.teacher_rotary_mpc = SimpleNamespace(releasing=False, saved=np.array([.2, .4]),
                                               rng=np.random.default_rng(17))
    env.steps += 1
    labels.remember(env, first, was_locked=True)
    alternate = env.teacher_query_view(alternates)
    alternate.teacher_release_pending = True
    alternate.teacher_load = (-1., .012, .016, .05)
    alternates.remember(env, alternate, was_locked=True)
    second = env.teacher_query_view(labels)
    labels.prime_label(second)
    assert second.teacher_load == second.teacher_last_side_load == proposal and second.teacher_load_step == 24
    assert second.teacher_axial_needed and second.teacher_rotary_mpc is not first.teacher_rotary_mpc
    second.teacher_rotary_mpc.saved[0] = -.8
    second.teacher_rotary_mpc.rng.random()
    assert first.teacher_rotary_mpc.saved[0] == .2
    assert first.teacher_rotary_mpc.rng.bit_generator.state != second.teacher_rotary_mpc.rng.bit_generator.state
    assert env.teacher_load is None and env.teacher_last_side_load is None and not env.teacher_release_pending
    # A different command cannot reuse this query's proposed load.
    other = env.teacher_query_view(labels)
    other.contract = SimpleNamespace(target_rot_rad=.6)
    labels.prime_label(other)
    assert other.teacher_load is None
    # A real loss of contact invalidates the proposal, even when a stale older
    # executed demonstration once loaded a pad and the fingers touch again.
    env.facts["firm"] = False
    env.steps += 1
    labels.remember(env, second, was_locked=True)
    env.teacher_load = env.teacher_last_side_load = proposal
    env.facts["firm"] = True
    recovered = env.teacher_query_view(labels)
    labels.prime_label(recovered)
    assert recovered.teacher_load is None and recovered.teacher_last_side_load is None


def test_worker_label_and_counterfactual_leave_real_teacher_and_actor_state_unchanged(tmp_path):
    from lrl_train.gcp_devices import configure_egl_worker

    gpu = int(os.environ.get("GCP_TEST_GPU", 0))
    configure_egl_worker(gpu)
    from lrl_train.gcp_env import GCPEnv
    from lrl_train.gcp_teacher import TeacherQueryWorkspace

    env = GCPEnv(123, tmp_path, preset="all_5_families", staged_reset_prob=0., gpu=gpu)
    queries = TeacherQueryWorkspace()

    def registers():
        robot = env.fast_rb
        planner = env.turn_rollout
        return pickle.dumps((env.teacher_load, env.teacher_load_step, env.teacher_last_side_load,
            env.teacher_axial_needed, env.teacher_rotary_mpc,
            env.teacher_grip_seated, env.teacher_release_pending, env.teacher_contact_acquired,
            env.contract, env.rng.bit_generator.state, env.steps, env.render_count,
            robot.base.steps, env.d.time, env.d.qpos, env.d.qvel, env.d.ctrl,
            robot._grip_cur, robot._kp, robot._kd, env.core.R_des, env.core.p_des, env.obs,
            None if planner is None else (planner.robot.base.steps, planner.robot.d.qpos)))

    try:
        _, info = env.reset(seed=602401, kind="turn", target_deg=75., staged=False)
        assert info["entry_ok"]
        before = registers()
        assert env.counterfactual_expert(with_metadata=True, workspace=queries) is None
        assert before == registers()
        # Stage the shaft at a physical pose shared by the stop/continue
        # contracts. Refresh both the contacts and depth observation there.
        span = abs(env.part.range[1] - env.part.range[0])
        near = max(np.deg2rad(25.), .30 * span)
        far = min(max(env.part.range) - env.initial_joint, np.deg2rad(85.), .80 * span)
        env.ss.set_joint(env.part.joint, env.initial_joint + .5 * (near + far))
        env.step(np.r_[np.zeros(7), 1.])
        before = registers()
        alternative = env.counterfactual_expert(with_metadata=True, workspace=queries)
        assert before == registers()
        assert alternative is not None
        nominal = env.teacher_query_view(queries).expert_action()
        duplicate = env.teacher_query_view(queries).expert_action()
        alt_goal, alt_action, alt_metadata = env.counterfactual_expert(with_metadata=True, workspace=queries)
        np.testing.assert_array_equal(nominal, duplicate)
        np.testing.assert_array_equal(alt_goal, alternative[0])
        np.testing.assert_array_equal(alt_action, alternative[1])
        assert alt_metadata == alternative[2] and before == registers()
        assert queries.planner is None or queries.planner is not env.turn_rollout
        active = (.0, .0, .01, .11)
        previous = (1., .01, .01, .11)
        env.teacher_load, env.teacher_last_side_load = active, previous
        from lrl_train.gcp_turn_mpc import RotaryMPC
        env.teacher_axial_needed, env.teacher_rotary_mpc = True, RotaryMPC.acquire(env)
        env.teacher_rotary_mpc.last_search = env.steps
        rng_state = copy.deepcopy(env.teacher_rotary_mpc.rng.bit_generator.state)
        before = registers()
        env.counterfactual_expert(with_metadata=True, workspace=TeacherQueryWorkspace())
        assert registers() == before
        snap = env.snapshot()
        env.teacher_last_side_load = None
        env.teacher_rotary_mpc.rng.random()
        env.restore(snap)
        assert env.teacher_load == active and env.teacher_last_side_load == previous
        assert env.teacher_axial_needed and env.teacher_rotary_mpc.rng.bit_generator.state == rng_state
        assert env.teacher_rotary_mpc.last_search == env.steps
        old = copy.deepcopy(snap)
        del old["state"]["teacher_last_side_load"]
        del old["state"]["teacher_axial_needed"]
        del old["state"]["teacher_rotary_mpc"]
        old["state"]["teacher_load"] = previous
        env.restore(old)
        assert env.teacher_last_side_load == previous
        assert env.teacher_axial_needed is None and env.teacher_rotary_mpc is None
    finally:
        env.close()


def test_place_label_retracts_after_supported_dwell_and_survives_small_motion():
    from atrace.gcp import ContactContract
    from lrl_train.gcp_env import GCPEnv
    from lrl_train.gcp_teacher import TeacherQueryWorkspace

    env = object.__new__(GCPEnv)
    env.entry_ok = True
    env.kind, env.key, env.starts, env.steps = "place", ("place", 31), 2, 54
    env.contract = ContactContract("place", "obj", "fixture", goal_region_ref=np.zeros(3),
                                   region_half_extents=(.025, .040, .0), trans_tolerance=.012)
    env.reference = env.p0 = np.zeros(3)
    env.Rref = np.eye(3)
    env.bid = 0
    env.d = SimpleNamespace(xmat=np.eye(3).reshape(1, 9))
    env.core = SimpleNamespace(p_des=np.zeros(3), R_des=np.eye(3))
    env.fast_rb = SimpleNamespace(eef_pose=lambda: (np.eye(3), np.zeros(3)), finger_opening=lambda: .046)
    env.approach = np.array([1., 0., 0.])
    env.fixture = SimpleNamespace(sill_height=.0)
    env.teacher_place_release = None
    obj = np.array([.030, .047, .0])  # Inside the rounded tolerance band near a corner.
    env.target_pos = lambda: obj
    env._on_target_support = lambda: True
    ws = TeacherQueryWorkspace()
    for tick in range(11):
        view = env.teacher_query_view(ws)
        ws.prime_label(view)
        act = view._place_teacher_action(*env.fast_rb.eef_pose())
        assert view.teacher_place_release[2] == 54 and act[7] > .5
        assert act[0] == (0. if tick < 8 else -1.)
        env.steps += 1
        obj[1] = .060  # outside acquisition tolerance but still supported
        ws.remember(env, view, False)
        assert env.teacher_place_release is None
    env._on_target_support = lambda: False
    obj[1] = .080
    ws.remember(env, view, False)
    moved = env.teacher_query_view(ws)
    ws.prime_label(moved)
    assert moved.teacher_place_release is None
    assert moved._place_teacher_action(*env.fast_rb.eef_pose())[7] == -1.


def test_door_label_commits_measured_one_pad_and_discards_distant_lost_contact():
    from lrl_train.gcp_env import GCPEnv
    from lrl_train.gcp_teacher import TeacherQueryWorkspace

    env = object.__new__(GCPEnv)
    env.entry_ok = True
    env.kind, env.key, env.starts, env.steps = "door", ("door", 7), 1, 27
    env.contract = SimpleNamespace(target_rot_rad=.9, rot_tolerance=.08, want_held_end=-1)
    env.part = SimpleNamespace(open=1., closed=0., joint="hinge", handle_half=(.005, .012))
    env.axis, env.anchor = np.array([0., 0., 1.]), np.array([-.3, 0., 0.])
    env.hinge = True
    env.ss = SimpleNamespace(_adr=lambda joint: (0, 0))
    env.bid, env.d = 0, SimpleNamespace(qvel=np.zeros(1), xmat=np.eye(3).reshape(1, 9))
    env.contact_R = np.eye(3)
    env.entry_hypothesis = "arc"
    env.teacher_grip_seated = env.teacher_contact_acquired = env.teacher_release_pending = False
    env.teacher_release_width = 0.
    env.progress = lambda: (0., .03)
    tcp = np.array([.009, 0., .003])
    env.p_contact = lambda: np.zeros(3)
    env.fast_rb = SimpleNamespace(eef_pose=lambda: (np.eye(3), tcp), finger_opening=lambda: .018)
    env.facts = dict(firm=False, left_target=True, right_target=False)
    env.command_width = .012
    ws = TeacherQueryWorkspace()
    previous = env.teacher_query_view(ws)
    previous.teacher_grip_seated = True
    ws.remember(env, previous, False)
    view = env.teacher_query_view(ws)
    ws.prime_label(view)
    assert view.teacher_grip_seated and view.teacher_contact_acquired
    assert view._swing_teacher_action(*env.fast_rb.eef_pose())[7] == -1.
    assert not env.teacher_grip_seated and not env.teacher_contact_acquired
    env.facts["left_target"] = False
    tcp[0] = .028
    env.steps += 1
    ws.remember(env, view, False)
    next_label = env.teacher_query_view(ws)
    ws.prime_label(next_label)
    assert not next_label.teacher_grip_seated and not next_label.teacher_contact_acquired
    assert next_label._swing_teacher_action(*env.fast_rb.eef_pose())[7] == 1.


def test_unlatched_rotary_query_prefers_safe_canonical_side_before_firm(monkeypatch):
    from lrl_train import gcp_teacher as teacher

    planner = object.__new__(teacher.GripRollout)
    planner.robot = SimpleNamespace(set_penetration_pairs=lambda _: None)
    planner.qadr = planner.dadr = 0
    planner.state = planner.state_spec = None
    monkeypatch.setattr(teacher.mujoco, "mj_getState", lambda *args: None)
    env = SimpleNamespace(kind="turn", pairs=None, m=None, d=SimpleNamespace(qpos=[0.], qvel=[0.]),
                          initial_joint=0., contract=SimpleNamespace(target_rot_rad=.9), axis=np.array([0., 0., 1.]),
                          anchor=np.zeros(3), p_contact=lambda: np.zeros(3), entry_ok=True,
                          fast_rb=SimpleNamespace(finger_opening=lambda: .020, last_substep_max_pen_m=0.),
                          facts=dict(firm=False, left_target=True, right_target=False), sensed_hold=False,
                          command_width=.020, slip_lost=False, regrasped=False)
    assert teacher.TeacherQueryWorkspace.locked(env)
    for difference, expected in [(.001, 1.), (-.001, 1.), (.15, -1.)]:
        def forecast(env, nominal, params, *args):
            side = params[0] if params is not None else 0.
            progress = .06 if side == 1. else .06 + difference if side == -1. else 0.
            return teacher.GripPrediction(progress, .2, 1., .0001, .002, .002, .005)
        monkeypatch.setattr(planner, "_forecast", forecast)
        assert planner.select(env, np.zeros(8))[0] == expected
        if abs(difference) < .01:
            assert planner.select(env, np.zeros(8), (-1.,))[0] == -1.
    env.facts["left_target"] = False
    assert not teacher.TeacherQueryWorkspace.locked(env)
