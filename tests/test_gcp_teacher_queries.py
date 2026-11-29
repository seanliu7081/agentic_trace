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
        for _ in range(110):
            before = registers()
            alternative = env.counterfactual_expert(with_metadata=True, workspace=queries)
            assert before == registers()
            if alternative is not None:
                break
            env.step(env.expert_action())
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
