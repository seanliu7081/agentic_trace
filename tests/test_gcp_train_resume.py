"""Training metadata, PPO handoff and full-state restart regressions."""
import copy
import json
import os
import subprocess
import sys

import numpy as np
import pytest
import torch

from lrl_train.train_gcp import (ACT_DIM, ROW_DIM, Agent, IMITATION_MODES, IMITATION_PHASES, arguments,
                                 inherit_policy_second_moments, mode_phase_weights, prepare_first_ppo,
                                 read_resume, restore_learner, rollout_advantages, save, update)


@pytest.mark.parametrize("occupied", [8, 5, 1])
def test_populated_mode_and_phase_mass_is_independent_of_counts(occupied):
    modes, phases = [], []
    for mode in range(occupied):
        for phase in range(1 + mode % len(IMITATION_PHASES)):
            repeats = 16 + (mode + 3 * phase) % 5
            modes.extend([mode] * repeats)
            phases.extend([phase] * repeats)
    modes = torch.tensor(modes)
    phases = torch.tensor(phases)
    weights = mode_phase_weights(modes, phases, torch.float64)
    weights /= weights.sum()
    for mode in range(occupied):
        rows = modes == mode
        assert weights[rows].sum().item() == pytest.approx(1 / occupied)
        present = phases[rows].unique()
        for phase in present:
            assert weights[rows & (phases == phase)].sum().item() == pytest.approx(1 / (occupied * len(present)))
    assert len(IMITATION_MODES) == 8


def test_short_phase_keeps_its_mass_across_rollout_minibatches():
    modes = torch.zeros(3072, dtype=torch.long)
    phases = torch.zeros_like(modes)
    phases[:4] = 1
    phases[4] = 2
    weights = mode_phase_weights(modes, phases, torch.float64)
    assert weights.mean() == pytest.approx(1.)
    ordinary = weights[phases == 0].sum()
    assert weights[:4].sum() == pytest.approx(ordinary)
    assert weights[4] == pytest.approx(ordinary / 4)


def test_bc_loss_independent_of_minibatch_partition_with_sparse_pairs():
    args = arguments(["--preset", "all_5_families", "--device", "cpu", "--bc-epochs", "1"])
    agent = Agent()
    optimizer = torch.optim.SGD(agent.parameters(), lr=0.)
    n = 32
    group = torch.zeros(n, dtype=torch.long)
    phase = (torch.arange(n) < 4).long()
    valid = torch.arange(n) < 7
    labels = torch.zeros(n, ACT_DIM)
    labels[:, 7] = torch.where(phase.bool(), 1., -1.)
    batch = dict(rows=torch.zeros(n, ROW_DIM), labels=labels, mode=group, phase=phase,
                 has_alternate=valid, alternate_goal=torch.zeros(n, 16), alternate_label=-labels,
                 alternate_mode=torch.where(valid, group, -1), alternate_phase=torch.where(valid, phase, -1))
    args.minibatch = n
    full = update(agent, optimizer, batch, "cpu", args, 1., bc_only=True)
    args.minibatch = 4
    assert update(agent, optimizer, batch, "cpu", args, 1., bc_only=True) == pytest.approx(full)


def test_zero_ppo_limit_finishes_both_warmup_stages(tmp_path):
    # The learner forks its rendering pool before initializing CUDA or EGL.
    # Exercise its normal CLI in a fresh process even when pytest already rendered a scene.
    subprocess.run(
        [sys.executable, "-m", "lrl_train.gcp_device_scope", "--gpus", "1", "--",
         sys.executable, "-m", "lrl_train.train_gcp", "--preset", "all_5_families", "--gpus", "1",
         "--workers", "1", "--device", "cpu", "--out", str(tmp_path), "--horizon", "4",
         "--bc-steps", "2", "--dagger-steps", "2", "--steps", "0", "--rollout", "2",
         "--bc-epochs", "1", "--archive-minutes", "0"],
        env={**os.environ, "CUDA_VISIBLE_DEVICES": ""}, check=True)
    report = json.loads((tmp_path / "training.json").read_text())
    assert report["warmup_complete"] and report["teacher_steps"] == report["dagger_steps"] == 2
    assert report["ppo_updates"] == report["total_ppo_steps"] == 0
    assert report["ppo_transitions_per_wall_s"] is None and report["wall_budgets"] == {}
    assert (tmp_path / "policy.pt").is_file()
    records = [json.loads(line) for line in (tmp_path / "updates.jsonl").read_text().splitlines()]
    assert [r["phase"] for r in records] == ["teacher_bc", "dagger"]


def test_mirrored_contact_mode_phase_and_one_time_grasp_credit():
    from types import SimpleNamespace
    from lrl_train.gcp_env import GCPEnv

    env = object.__new__(GCPEnv)
    env.kind, env.hinge = "door", True
    env.part = SimpleNamespace(open=-1., closed=0.)
    env.contract = SimpleNamespace(family="push_pull", target_rot_rad=-.6, carried_at_entry=False,
                                   want_held_end=-1)
    env.approach = np.array([1., 0., 0.])
    env.direction = -env.approach
    env._at_target = lambda: False
    env.slip_lost = env.regrasped = env.first_grasp_credited = env.teacher_release_pending = False
    env.facts = {"firm": False, "push_face_loaded": True, "separation_m": .012, "width_m": .07}
    closed = -np.ones(8)
    assert env.imitation_metadata(-closed) == ("door_pull", "approach")
    assert env.imitation_metadata(closed) == ("door_pull", "grasp_acquisition")
    assert env.imitation_metadata(np.full(8, .1)) == ("door_pull", "grasp_acquisition")
    env.grasp_streak = 2
    assert env._first_grasp_reward(False) == 0.
    env.facts["firm"] = True
    env.grasp_streak = 3
    assert env.imitation_metadata(closed) == ("door_pull", "grasp_loaded")
    assert env._first_grasp_reward(True) == 0.
    env.grasp_streak += 1
    assert env.first_grasp_credited and env._first_grasp_reward(False) == 0.
    # The first acquisition on an unfinished mechanism in another episode earns credit.
    env.grasp_streak, env.first_grasp_credited = 3, False
    assert env._first_grasp_reward(False) == .30
    assert env._first_grasp_reward(False) == 0.
    env.first_grasp_credited = False
    env.contract.target_rot_rad = .6
    env.direction = env.approach
    assert env.imitation_metadata(closed) == ("door_push", "face_loaded")
    assert env._first_grasp_reward(False) == 0.
    env._at_target = lambda: True
    assert env.imitation_metadata(-closed) == ("door_push", "release")


def test_teacher_grasp_preshape_and_hysteresis():
    from types import SimpleNamespace
    from lrl_train.gcp_env import GCPEnv
    env = object.__new__(GCPEnv)
    env.part = SimpleNamespace(handle_half=(.0225, .0225))
    env.teacher_grip_seated = False
    env.fast_rb = SimpleNamespace(finger_opening=lambda: .04)
    env.facts = {"left_target": False, "right_target": False, "firm": False}
    tcp, rotation = np.zeros(3), np.eye(3)
    # A 45 mm knob cannot enter 40 mm jaws.
    assert env._mechanism_entry_width(tcp, tcp, rotation, .012) == .08
    env.fast_rb.finger_opening = lambda: .075
    assert env._mechanism_entry_width([.002, .003, .025], tcp, rotation, .012) == .08
    target = np.array([.002, .013, .009])
    assert env._mechanism_entry_width(target, tcp, rotation, .012) == 0.
    env.fast_rb.finger_opening = lambda: .046
    assert env._mechanism_entry_width(target + [0., 0., .004], tcp, rotation, .012) == 0.
    assert env._mechanism_entry_width(target + [0., 0., .03], tcp, rotation, .012) == .08


def test_staged_grasp_reward_latch_survives_restore(tmp_path):
    from lrl_train.gcp_env import GCPEnv
    env = GCPEnv(123, tmp_path, gpu=1, preset="all_5_families", evaluation=True, staged_reset_prob=0.)
    try:
        env.reset(seed=602401, kind="door", staged=False)
        assert env.entry_ok and not env.first_grasp_credited
        fresh = env.snapshot()
        for _ in range(60):
            env.step(env.expert_action())
            if env.first_grasp_credited:
                break
        assert env.grasp_streak >= 3 and env.first_grasp_credited
        staged = env.snapshot()
        env.buffer = [staged]
        env._draw_stage(None, None)
        assert env.staged and env.first_grasp_credited
        assert env._first_grasp_reward(False) == 0.
        # An old staged bank cannot reliably reconstruct a previously lost contact.
        del staged["state"]["first_grasp_credited"], staged["state"]["teacher_grip_seated"]
        env.restore(staged)
        assert env.first_grasp_credited and env.teacher_grip_seated
        env.restore(fresh)
        assert not env.first_grasp_credited and not env.teacher_grip_seated
    finally:
        env.close()


def test_full_checkpoint_next_update(tmp_path):
    args = arguments(["--preset", "all_5_families", "--device", "cpu"])
    assert args.gripper_std == .24
    assert arguments(["--preset", "smoke_door_drawer", "--device", "cpu"]).gripper_std == .095
    assert (args.workers, args.bc_steps, args.dagger_steps, args.counterfactual_coef,
            args.reward_mode, args.target_kl) == (72, 73728, 110592, .25, "centered", .04)
    def learner():
        agent = Agent()
        agent.training_manifest = {}
        return agent, torch.optim.Adam(agent.parameters()), torch.optim.Adam(agent.policy.parameters())

    def step(agent, optimizer, teacher):
        for parameters, opt in [(agent.policy.parameters(), teacher), (agent.parameters(), optimizer)]:
            opt.zero_grad()
            sum(p.square().mean() for p in parameters).backward()
            opt.step()

    model, optimizer, teacher = learner()
    rng = np.random.default_rng(5)
    step(model, optimizer, teacher)
    counters = dict(steps=12, updates=2, bc_steps=25, dagger_steps=30, last_refresh=2,
                    teacher_refresh_steps=10, rollout_generation=1, warmup_closed=True)
    path = tmp_path / "policy.pt"
    save(path, model, optimizer, teacher, args, rng, counters)
    state = read_resume(path, args)
    assert {k:state[k] for k in counters} == counters
    expected_np, expected_torch = rng.random(), torch.rand(3)
    step(model, optimizer, teacher)
    other, other_opt, other_teacher = learner()
    other_rng = np.random.default_rng(6)
    restore_learner(state, other, other_opt, other_teacher, other_rng)
    assert other_rng.random() == expected_np
    assert torch.equal(torch.rand(3), expected_torch)
    step(other, other_opt, other_teacher)
    assert all(torch.equal(value, other.state_dict()[key]) for key, value in model.state_dict().items())
    del state["supervised_optimizer"]
    torch.save(state, path)
    with pytest.raises(ValueError, match="full learner"):
        read_resume(path, args)


def test_inherited_adam_accepts_step_that_cold_sign_update_rolls_back():
    # The high-gain input makes an unscaled first Adam sign step overshoot the
    # same exact rollout KL bound used in training, even with a small gradient.
    class HighGainAgent(Agent):
        def __init__(self):
            torch.nn.Module.__init__(self)
            self.policy = torch.nn.Linear(1, ACT_DIM, bias=False)
            self.critic = torch.nn.Linear(1, 1)
            self.log_std = torch.nn.Parameter(torch.full((ACT_DIM,), -2.))
            torch.nn.init.zeros_(self.policy.weight)

        def logits(self, rows):
            return self.policy(rows)

        def value(self, rows):
            return self.critic(rows).flatten()

    args = arguments(["--preset", "all_5_families", "--device", "cpu", "--gpus", "1", "--epochs", "1",
                      "--no-balanced-imitation"])
    model = HighGainAgent()
    teacher = torch.optim.Adam(model.policy.parameters(), lr=0.)
    for _ in range(5):
        model.policy.weight.grad = torch.ones_like(model.policy.weight)
        teacher.step()
    moment = copy.deepcopy(teacher.state[model.policy.weight])
    inherited = torch.optim.Adam(model.parameters(), lr=.002)
    cold = torch.optim.Adam(model.parameters(), lr=.002)
    rows = torch.full((8, 1), 50.)
    groups = torch.zeros(8, dtype=torch.long)
    with torch.no_grad():
        old = model.distribution(model.logits(rows))
        batch = dict(rows=rows, adv=torch.zeros(8), returns=model.value(rows), family=groups, mode=groups,
                     phase=groups, region=groups, labels=torch.full_like(old.mean, .001), actions=old.mean,
                     old_std=old.scale[0], old_mean=old.mean, logp=old.log_prob(old.mean).sum(-1))

    update(model, cold, batch, "cpu", args, 1.)
    assert model.update_stats["gradient_steps"] == 0
    assert model.update_stats["rejected_minibatch_kl"] > args.target_kl
    assert sum(model.update_stats["rejected_minibatch_kl_by_action"]) == pytest.approx(
        model.update_stats["rejected_minibatch_kl"])
    assert not cold.state and torch.count_nonzero(model.policy.weight) == 0
    assert inherit_policy_second_moments(model.policy, inherited, teacher) == 1
    state = inherited.state[model.policy.weight]
    assert torch.equal(state["step"], moment["step"])
    assert torch.equal(state["exp_avg_sq"], moment["exp_avg_sq"])
    assert torch.count_nonzero(state["exp_avg"]) == 0
    assert model.log_std not in inherited.state
    update(model, inherited, batch, "cpu", args, 1., noise_step_scale=1/3)
    assert model.update_stats["gradient_steps"] == 1
    assert 0. < model.update_stats["max_accepted_minibatch_kl"] <= args.target_kl
    assert model.log_std.detach().tolist() == pytest.approx([-2. + .002/3] * ACT_DIM, abs=1e-6)
    assert state["step"] == moment["step"] + 1 and state["exp_avg"].abs().sum() > 0
    assert inherit_policy_second_moments(model.policy, inherited, teacher) == 0
    for name in moment:
        assert torch.equal(moment[name], teacher.state[model.policy.weight][name])


def test_all_families_update_detects_nonfinite_parameters_outside_the_loss():
    args = arguments(["--preset", "all_5_families", "--device", "cpu", "--gpus", "1", "--bc-epochs", "1"])
    agent = Agent()
    teacher = torch.optim.Adam(agent.policy.parameters())
    with torch.no_grad():
        agent.log_std[0] = torch.inf
    group = torch.zeros(2, dtype=torch.long)
    batch = dict(rows=torch.zeros(2, ROW_DIM), region=group, mode=group, phase=group,
                 labels=torch.ones(2, ACT_DIM))
    with pytest.raises(FloatingPointError, match="Non-finite learner parameters: log_std"):
        update(agent, teacher, batch, "cpu", args, 1., bc_only=True)


def test_first_ppo_refits_critic_rebuilds_worker_gae_and_resumes(tmp_path):
    args = arguments(["--preset", "all_5_families", "--device", "cpu", "--gpus", "1", "--epochs", "1"])
    torch.manual_seed(73)

    def learner():
        agent = Agent()
        agent.training_manifest = {}
        opt = torch.optim.Adam([{"params": [*agent.policy.parameters(), agent.log_std], "lr": 2e-5},
                                {"params": agent.critic.parameters(), "lr": 1e-3}])
        supervised = torch.optim.Adam(agent.policy.parameters(), lr=1e-4)
        return agent, opt, supervised

    model, optimizer, teacher = learner()
    rows = torch.randn(6, ROW_DIM) * .1
    teacher.zero_grad()
    (model.logits(rows).tanh() - .3).square().mean().backward()
    teacher.step()
    bootstrap_rows = torch.randn(2, ROW_DIM) * .1
    trajectory = [[0, 3, 5], [1, 2, 4]]
    rewards = np.array([1., 2., 3., 4., 5., 6.], np.float32)
    done = np.array([False, False, False, True, True, False])
    groups = torch.zeros(6, dtype=torch.long)
    with torch.no_grad():
        values = model.value(rows).numpy()
        adv = rollout_advantages(rewards, done, values, model.value(bootstrap_rows).numpy(), trajectory)
        old = model.distribution(model.logits(rows))
        actions = old.sample()
        rollout = dict(rows=rows, family=groups, mode=groups, phase=groups, region=groups,
                       actions=actions, old_mean=old.mean, old_std=old.scale[0],
                       logp=old.log_prob(actions).sum(-1), returns=adv + values, adv=adv,
                       value_inputs=(rewards, done, trajectory, bootstrap_rows))

    counters = dict(steps=0, updates=0, bc_steps=3, dagger_steps=3, last_refresh=0,
                    teacher_refresh_steps=0, rollout_generation=0, warmup_closed=False)
    rng = np.random.default_rng(9)
    path = tmp_path / "after_dagger.pt"
    save(path, model, optimizer, teacher, args, rng, counters)
    state = read_resume(path, args)
    actor_before = copy.deepcopy(model.policy.state_dict())
    noise_before = model.log_std.detach().clone()

    def first_update(agent, opt, demonstration):
        batch = copy.deepcopy(rollout)
        stats = prepare_first_ppo(agent, opt, demonstration, batch, "cpu", minibatch=2)
        assert stats["inherited_policy_tensors"] == len(list(agent.policy.parameters()))
        assert stats["critic_only_steps"] == 9 and stats["critic_loss_after"] < stats["critic_loss_before"]
        assert stats["mean_abs_advantage_change"] > 0 and "value_inputs" not in batch
        assert torch.equal(agent.log_std, noise_before) and agent.log_std not in opt.state
        for name, value in agent.policy.state_dict().items():
            assert torch.equal(value, actor_before[name])
        with torch.no_grad():
            v = agent.value(rows).numpy()
            tail = agent.value(bootstrap_rows).numpy()
        expected = np.zeros(6)
        expected[3], expected[4] = rewards[3] - v[3], rewards[4] - v[4]
        expected[5] = rewards[5] - v[5] + .99 * tail[0]
        for current, following in [(0, 3), (2, 4), (1, 2)]:
            expected[current] = rewards[current] - v[current] + .99*v[following] + .99*.95*expected[following]
        np.testing.assert_allclose(batch["adv"], expected, rtol=1e-6)
        np.testing.assert_allclose(batch["returns"], expected + v, rtol=1e-6)
        update(agent, opt, batch, "cpu", args, 0., noise_step_scale=1/3)
        assert agent.update_stats["gradient_steps"] == 1
        return stats

    expected_stats = first_update(model, optimizer, teacher)
    restored, restored_opt, restored_teacher = learner()
    restore_learner(state, restored, restored_opt, restored_teacher, rng)
    assert first_update(restored, restored_opt, restored_teacher) == expected_stats
    for name, value in model.state_dict().items():
        assert torch.equal(value, restored.state_dict()[name])
    for i, moment in optimizer.state_dict()["state"].items():
        for name, value in moment.items():
            assert torch.equal(value, restored_opt.state_dict()["state"][i][name])
