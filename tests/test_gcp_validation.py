"""Denominators and observability of the Step 1B frozen-actor audit."""
from lrl_train.gcp_evaluation import FIRM, SINGLE, VISIBLE, funnel, pair_summary, slips_summary, tracking


def test_entry_failures_and_threshold_equality_cannot_be_safe_successes():
    rows = [
        dict(entered=True, success=True, safe_success=True, max_pen_m=.00099),
        dict(entered=True, success=True, safe_success=False, max_pen_m=.001),
        dict(entered=False, success=False, safe_success=False, max_pen_m=.0011)]
    scores = funnel(rows)
    assert scores["entry_coverage"]["rate"] == 2/3
    assert scores["conditional_success"]["rate"] == 1.
    assert scores["unconditional_safe_success"]["rate"] == 1/3
    assert scores["penetration_over_1mm"]["rate"] == 1/3


def test_reverse_command_and_fresh_intervention_denominators():
    def leg(success, endpoint):
        return {"entered": True, "success": success, "final_joint": endpoint}
    rows = [{"sign": -1, "branches": {"a": leg(True, -50), "b": leg(False, 30)}},
            {"branches": {}}]
    score = pair_summary(rows, "drawer_reverse")
    assert score["endpoint_separation_median"] == 80.
    assert score["both_goals_met"]["rate"] == 0.
    assert score["individual_goal_success"]["a"]["rate"] == .5
    good = dict(entered=True, injected=True, lost=True, regained=True, policy_recovered=True, safe_success=True)
    no_loss = {**good, "injected": False, "lost": False}
    slips = slips_summary([{"branches": {"fresh": good, "prepared": good}},
                           {"branches": {"fresh": no_loss}}, {"branches": {}}])
    assert slips["fresh"]["recovery_all_starts"]["rate"] == 1/3
    assert slips["fresh"]["recovery_given_actual_loss"]["rate"] == 1.
    assert slips["prepared"]["availability"]["rate"] == 1/3


def test_full_episode_invisibility_and_all_frame_percentile():
    def row(panel, label, flags, errors):
        branch = dict(centered_rotary=True, fully_invisible=not any(f & VISIBLE for f in flags),
                      frame_data=[[i, e, f] for i, (e, f) in enumerate(zip(errors, flags))])
        return dict(kind="turn", panel=panel, branches={label: branch})
    result = tracking([row("turn", "natural", [SINGLE, 0], [2., 4.]),
                       row("turn_extent", "a", [VISIBLE | FIRM], [10.])])
    natural = result["natural_starts"]["turn"]["strata"]
    all_actor = result["all_actor_trajectories"]["turn"]["strata"]
    assert natural["all"]["frames"] == 2
    assert all_actor["all"]["frames"] == 3 and all_actor["all"]["max"] == 10.
    assert all_actor["fully_invisible_knob"]["p95"] == 3.9
    assert all_actor["single_pad"]["frames"] == 1
    assert all_actor["slipping"]["frames"] == 0
    assert all_actor["slipping"]["p95"] is None


def test_release_measurement_distinguishes_arrival_from_release_and_retention():
    from lrl_train.gcp_evaluation import AT_RELEASE_TARGET, RELEASE_COMPLETE, release_summary
    pending = AT_RELEASE_TARGET
    clear = AT_RELEASE_TARGET | RELEASE_COMPLETE
    def run(flags, success):
        return {"frame_data": [[i, 0., f] for i, f in enumerate(flags)], "success": success}
    rows = [run([clear] * 10, True), run([pending] + [clear] * 10, True),
            run([pending, clear, 0], False), run([pending], False), run([], False)]
    stats = release_summary(rows)
    assert stats["at_target"]["rate"] == 4/5
    assert stats["released_given_target"]["rate"] == 3/4
    assert stats["subsequently_released"]["rate"] == 2/3
    assert stats["retained_given_target"]["rate"] == 2/4
    assert release_summary([rows[-1]])["retained_given_target"]["rate"] is None
