"""Render the completed procedural pilot's frozen-actor evidence."""
import json
import os
from pathlib import Path

from .gcp_evaluation import TASKS


def fmt(value):
    return "无样本" if value is None else f"{value:.2f}"


def ratio(data):
    return f'{data["count"]}/{data["n"]}'


def write_report(run, best, final, out, candidates=()):
    run = Path(run)
    def link(label, path):
        return f"[{label}]({os.path.relpath(path, run)})"
    def sources(row):
        return " · ".join((link("权重", row["checkpoint"]), link("分母与分层指标", row["result_file"]),
                           link("逐起点、逐分支与逐帧记录", row["trajectories"])))
    summary = best["summary"]
    findings, insufficient, confidence_notes = [], [], []
    door_extent = summary["same_snapshot"]["door_extent"]
    for arm, target in (("a", 40), ("b", 75)):
        score = door_extent["individual_goal_success"][arm]
        if score["rate"] < .85:
            findings.append(f"同门 {target}° 成功 {ratio(score)}，低于既定 85%")
        elif score["ci95"][0] < .85:
            confidence_notes.append(f"同门 {target}° 点估达标，95% Wilson 下界 {score['ci95'][0]:.0%} 仍低于 85%")
    for task, data in summary["task_funnel"].items():
        score = data["unconditional_safe_success"]
        if score["count"] == 1:
            insufficient.append(f"{task} 自然起点安全成功仅 1 次（{ratio(score)}）")
        if not score["count"]:
            findings.append(f"{task} 的自然起点安全成功为 {ratio(score)}")
    for panel, data in summary["same_snapshot"].items():
        point = data["endpoint_separation_median"]
        if point is None:
            insufficient.append(f"{panel} 没有共同入场的终点分离观测")
        elif point <= 0:
            findings.append(f"{panel} 指令方向上的终点分离中位数为 {point:.2f} {data['unit']}")
        ordered = data["ordered_endpoints"]
        if ordered["ci95"] and ordered["ci95"][0] <= .50:
            insufficient.append(f"{panel} 终点顺序正确 {ratio(ordered)}，95% 区间未排除半数或更低")
        if data["both_goals_met"]["count"] == 1:
            insufficient.append(f"{panel} 仅有一个起点的双目标均达标")
        if not data["both_goals_met"]["count"]:
            findings.append(f"{panel} 同快照双目标成功为 {ratio(data['both_goals_met'])}")
    for panel, data in summary["slip_recovery"].items():
        for mode in ("fresh", "prepared"):
            group = data[mode]
            loss_rate = group["recovery_given_actual_loss"]
            if not loss_rate["n"]:
                insufficient.append(f"{panel}/{mode} 未获得真实失握样本，恢复率无法估计")
            elif loss_rate["rate"] < .60:
                findings.append(f"{panel}/{mode} 真实失握恢复 {ratio(loss_rate)}，低于既定 60%")
            elif loss_rate["n"] == 1:
                insufficient.append(f"{panel}/{mode} 仅观察到一次真实失握")
            elif loss_rate["ci95"][0] < .60:
                confidence_notes.append(f"{panel}/{mode} 恢复 {ratio(loss_rate)}，95% Wilson 下界低于 60%")
            if mode == "fresh" and group["recovery_all_starts"]["rate"] < .60:
                findings.append(f"{panel}/fresh 从交接开始计入所有起点，失握后安全完成 {ratio(group['recovery_all_starts'])}，低于 60%")
    for task in TASKS:
        data = summary["tracking"]["all_actor_trajectories"][task]
        score = data["strata"]["all"]
        bound = 12. if task in ("place", "pick", "planar_push") else 5.
        if score["p95"] is None or score["p95"] > bound or (bound == 12. and score["max"] > 30.):
            findings.append(f"{task} 自主轨迹跟踪 P95 / Max 为 {fmt(score['p95'])} / {fmt(score['max'])} {data['unit']}")
    blind = summary["tracking"]["all_actor_trajectories"]["turn"]["strata"]["fully_invisible_knob"]
    if not blind["frames"]:
        insufficient.append("全程注册不可见的居中旋钮无观测帧")
    elif blind["p95"] > 5.:
        findings.append(f"全程注册不可见旋钮跟踪 P95 为 {blind['p95']:.2f}°，高于 5°")
    lines = ["# 五类短训因果与跟踪核验报告", "",
             ("**建议暂缓 36 小时正式长训。** 选中权重的实测薄弱项如下。" if findings else
              "**证据不足，建议暂缓 36 小时正式长训。**" if insufficient else
              "**建议放行 36 小时训练。** 选中权重在六类自然起点、各组配对指令和双向失握中均出现了有效完成，跟踪误差处于此前开发参考范围。"),
             ""]
    lines.extend("- " + finding for finding in findings)
    if insufficient:
        lines += ["", "以下条件的样本覆盖或统计确定性仍不足。", ""]
        lines.extend("- " + item for item in insufficient)
    if confidence_notes:
        lines += ["", "达到点估参考值的指标仍存在抽样不确定性。", ""]
        lines.extend("- " + item for item in confidence_notes)
    lines += ["", "本次评估使用冻结策略与程序化开发种子。40°/75° 各 85% 和真实失握恢复 60% 沿用 Step 1A 参考。"
              "原 50 次实际失握与 Step 1B 未见基线对比均有各自的独立验收协议。"
              "建议依据短训是否呈现可复现的任务、指令和真实失握恢复信号，并参考历史跟踪上限。"
              "项目尚未规定短训各任务最小成功率。正式 Step 1B 另需每类 400 个未见起点与同起点基线比较。",
              "", f"每个自然任务及每个因果场景预抽 {best['n_per_scenario']} 个起点。种子起始值为 {best['first_seed']}。"
              "未入场计入无条件分母，同快照比较保持物理状态、伺服状态、随机流和非目标策略输入一致。"
              "所有准备段和干预段均由冻结 Actor 执行。", "",
              f"- 选中 SHA256 `{best['sha256']}`。{sources(best)}",
              f"- 最终 SHA256 `{final['sha256']}`。{sources(final)}",
              f"- {link('全存档选模清单', Path(out) / 'selection.json')}", ""]
    training_file = run / "training.json"
    if training_file.exists():
        training = json.loads(training_file.read_text())
        if "loop_wall_seconds" in training:
            lines += [f"试训循环 {training['loop_wall_seconds']/60:.1f} 分钟，其中 PPO 阶段 "
                      f"{training['phase_wall_seconds'].get('ppo', 0)/60:.1f} 分钟、{training['total_ppo_steps']:,} 步。"
                      f"行为克隆 / DAgger / 后续教师刷新各 {training['teacher_steps']:,} / {training['dagger_steps']:,} / "
                      f"{training['teacher_refresh_steps']:,} 步。{link('训练计时与渲染统计', training_file)}", ""]
    if candidates:
        lines += ["## 逐存档复验", "",
                  "同一组自然起点上的安全成功数，以及冻结 Actor 各分支的逐帧跟踪误差。", "",
                  "|存档|pick 安全成功|place 安全成功|turn 感知持握但物理未夹稳帧|该分层 P95 (°)|drawer 遮挡帧|遮挡 P95 (mm)|",
                  "|---|---:|---:|---:|---:|---:|---:|"]
        for row in candidates:
            funnel = row["summary"]["task_funnel"]
            tracking = row["summary"]["tracking"]["all_actor_trajectories"]
            turn = tracking["turn"]["strata"]["sensed_hold_without_firm"]
            drawer = tracking["drawer"]["strata"]["invisible"]
            lines.append(f"|{link(Path(row['checkpoint']).name, row['result_file'])}|"
                         f"{ratio(funnel['pick']['unconditional_safe_success'])}|{ratio(funnel['place']['unconditional_safe_success'])}|"
                         f"{turn['frames']}|{fmt(turn['p95'])}|{drawer['frames']}|{fmt(drawer['p95'])}|")
        lines.append("")
    snapshots = [("选中权重", best)]
    if final["sha256"] != best["sha256"]:
        snapshots.append(("最终权重", final))
    else:
        lines += ["最终权重与选中权重字节相同，以下结果适用于两者。", ""]
    for name, row in snapshots:
        summary = row["summary"]
        lines += [f"## {name}", "", "### 六类自然起点", "",
                  "|任务|入场 / 起点|成功 / 入场|安全成功 / 起点（95% Wilson 区间）|穿模 >1 mm / 起点|穿模 P95 mm|",
                  "|---|---:|---:|---:|---:|---:|"]
        for task, f in summary["task_funnel"].items():
            ci = f["unconditional_safe_success"]["ci95"]
            lines.append(f"|{task}|{ratio(f['entry_coverage'])}|{ratio(f['conditional_success'])}|"
                         f"{ratio(f['unconditional_safe_success'])} ({ci[0]:.0%}–{ci[1]:.0%})|"
                         f"{ratio(f['penetration_over_1mm'])}|{fmt(f['penetration_p95_mm'])}|")
        if "release" in summary:
            lines += ["", "### 自然起点到位后的释放", "",
                      "|任务|曾到位 / 全部起点|完成脱离 / 曾到位|曾到位且仍待脱离|随后完成脱离 / 待脱离|末尾连续保持 10 步 / 曾到位|",
                      "|---|---:|---:|---:|---:|---:|"]
            for task, data in summary["release"].items():
                lines.append(f"|{task}|{ratio(data['at_target'])}|{ratio(data['released_given_target'])}|"
                             f"{data['pending_release']}|{ratio(data['subsequently_released'])}|{ratio(data['retained_given_target'])}|")
            lines += ["", "脱离要求两指离开目标。携带入场还要求撤手超过 35 mm。"]
        lines += ["", "安全成功要求末尾连续 10 步满足目标，整局禁止穿模最大值严格小于 1 mm。", "",
                  "### 同快照指令检验", "",
                  "|指令对|共同入场 / 起点|A 成功|B 成功|双目标成功 / 起点|终点方向正确 / 配对|实测终点分离中位数|指令分离|",
                  "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for panel, data in summary["same_snapshot"].items():
            lines.append(f"|{panel}|{data['both_entered']}/{data['starts']}|{ratio(data['individual_goal_success']['a'])}|"
                         f"{ratio(data['individual_goal_success']['b'])}|{ratio(data['both_goals_met'])}|{ratio(data['ordered_endpoints'])}|"
                         f"{fmt(data['endpoint_separation_median'])} {data['unit']}|{data['expected_separation']} {data['unit']}|")
        lines += ["", "### 15° 自主滑脱重抓", "",
                  "|开门方向 / 开始条件|可用 / 起点|触发|真实失握|失握后安全完成 / 全部起点|失握后安全完成 / 真实失握|",
                  "|---|---:|---:|---:|---:|---:|"]
        for panel, both in summary["slip_recovery"].items():
            for mode, data in both.items():
                lines.append(f"|{panel} / {mode}|{ratio(data['availability'])}|{data['injected']}|{data['actual_losses']}|"
                             f"{ratio(data['recovery_all_starts'])}|{ratio(data['recovery_given_actual_loss'])}|")
        lines += ["", "### 冻结 Actor 全帧在线跟踪", "",
                  "|任务 / 物理量|分层|帧数|P95|Max|", "|---|---|---:|---:|---:|"]
        for task, data in summary["tracking"]["all_actor_trajectories"].items():
            for group, stats in data["strata"].items():
                lines.append(f"|{task} ({data['unit']})|{group}|{stats['frames']}|{fmt(stats['p95'])}|{fmt(stats['max'])}|")
        lines += ["", "全帧统计覆盖自然回合及各干预分支。逐帧文件保留原始估计、真值和可见性/接触标记，各分层可重叠。"
                  "分层中 0 帧表示本次没有得到该条件的证据。", ""]
    target = run / "STEP1B_PILOT_REPORT.md"
    temp = target.with_suffix(".tmp")
    temp.write_text("\n".join(lines))
    temp.replace(target)
