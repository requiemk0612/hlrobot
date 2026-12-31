"""Generate the Chinese report from all committed episode records."""

import json

import numpy as np

from hl.scene import ROOT

from .experiment import read, report

PHASE = {
    "mount": "上车起步",
    "speed": "持续高速",
    "turn1": "第一弯",
    "avoid": "五组避障",
    "signals": "三次选线",
    "disturbance": "抗扰",
    "hill": "上下坡",
    "step": "台阶",
    "turn2": "反向弯",
    "course": "12 道门",
    "trick": "技巧与恢复",
    "stop": "停车下车",
}
FAIL = {
    "fall": "摔倒",
    "recovery": "接踏恢复",
    "one_foot": "单脚驱动",
    "narrow": "窄道",
    "collision": "碰撞",
    "joint_angle": "关节角",
    "gate": "过门",
    "backtrack": "后退",
    "boundary": "越界",
    "launch": "起步",
    "wrong_pad": "感应垫",
    "pedaling": "踩踏",
    "support": "违规撑地",
    "step": "台阶",
    "disturbance": "抗扰",
    "dismount": "下车",
    "speed": "速度",
    "turn": "转弯",
}


def frac(r):
    return f"{r['wins']}/{r['n']}"


def render(root):
    lines = []
    add = lines.append
    add("# 山路实验数据\n")
    add(
        "所有汇总从逐趟记录生成。每组场景在仿真前一次性存盘。表内每项占比的分母都是该组全部样本，失败后不再增加距离。置信区间用 Wilson 95% 区间，反映单批抽样不确定性。压力组与标准组分别统计。\n"
    )
    add(
        "第一轮与第二轮标准组均未达标，相应两个压力组也已随之转作开发记录。各轮使用独立初态、路线和障碍组合。早期样本不并入新一轮成绩。单脚技巧和接踏恢复合并计数，下车通过要求在停车区扶车站满 3 秒。\n"
    )
    entries = []
    groups = {}
    for path in sorted(root.glob("*/manifest.json")):
        folder = path.parent
        name = folder.name
        meta = json.loads(path.read_text())
        rows = read(folder / "results.jsonl")
        assert len(rows) == len(meta["policies"]) * meta["count"]
        stats = report(rows)
        groups[name] = (meta, rows, stats)
        for policy in stats:
            entries.append((name, policy))
    add("## 完整骑行\n")
    add(
        "表内距离、连续骑行时间、高速时间是包括失败在内的均值。失败列按首次违规统计，普通和高难两列均给出成功数与总数。弯角至少 122° 或台阶至少 45 mm 即为高难。\n"
    )
    add(
        "| 样本 | 策略 | 通过 | 成功率 | 95% 区间 | 普通 | 高难 | 距离 m | 骑行 s | 高速 s | 失败原因 |"
    )
    add("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|")

    def key(item):
        name, policy = item
        label = groups[name][0]["split"]
        return (
            int(label[-1]),
            ["train", "val", "test", "stress"].index(label[:-1]),
            name,
            policy,
        )

    entries.sort(key=key)
    for name, p in entries:
        meta, rows, d = groups[name]
        r = d[p]
        ci = r["ci"]
        difficulty = [
            frac(r["difficulty"][k]) if k in r["difficulty"] else "—"
            for k in ("moderate", "hard")
        ]
        causes = (
            "、".join(f"{FAIL.get(k, k)} {v}" for k, v in sorted(r["failures"].items()))
            or "无"
        )
        add(
            f"| [{name}](../trail_evidence/{name}/results.jsonl) | {p} | {frac(r)} | {100 * r['rate']:.1f}% | {100 * ci[0]:.1f}–{100 * ci[1]:.1f}% | {' | '.join(difficulty)} | {r['distance']:.1f} | {r['riding']:.2f} | {r['fast']:.2f} | {causes} |"
        )
    add("\n## 配对验证\n")
    add(
        "同一次验证使用完全相同的初态和路线。表内四个结果互斥，每行相加得到配对路线数。\n"
    )
    add("| 样本 | 方案 A | 方案 B | 均完成 | 仅 A 完成 | 仅 B 完成 | 均失败 |")
    add("|---|---|---|---:|---:|---:|---:|")
    for name in sorted(groups):
        if not name.startswith("val"):
            continue
        meta, rows, stats = groups[name]
        a, b = sorted(stats)
        pairs = {
            k: {r["state"]: r["success"] for r in rows if r["policy"] == k}
            for k in (a, b)
        }
        assert pairs[a].keys() == pairs[b].keys() and len(pairs[a]) == meta["count"]
        counts = [0] * 4
        for state in pairs[a]:
            counts[2 * int(not pairs[a][state]) + int(not pairs[b][state])] += 1
        add(f"| {name} | {a} | {b} | " + " | ".join(map(str, counts)) + " |")
    add("\n## 逐项通过数\n")
    add(
        "第一轮未设置感应垫。第二轮起，三组亮灯垫和第一轮所有要求同时计分。通过上坡抗扰需要完成第二次侧推后的恢复，因此表格中有些项目在时间上重叠。\n"
    )
    add("| 样本 / 策略 | 总数 | " + " | ".join(PHASE.values()) + " |")
    add("|---|" + "---:|" * (len(PHASE) + 1))
    for name, p in entries:
        r = groups[name][2][p]
        add(
            f"| {name} / {p} | {r['n']} | "
            + " | ".join(str(r["phases"].get(k, {}).get("wins", "—")) for k in PHASE)
            + " |"
        )
    add("\n## 冻结后抽样\n")
    for name, p in entries:
        meta, rows, stats = groups[name]
        if not name.startswith(("test", "stress")):
            continue
        r = stats[p]
        cases = [row["course"] for row in read(root / name / "scenarios.jsonl")]
        add(f"### {name} · {p}\n")
        add(
            f"版本 `{meta['git'][:10]}`，主种子 `{meta['master']}`。[配置](../trail_evidence/{name}/manifest.json) · [初态与路线](../trail_evidence/{name}/scenarios.jsonl) · [统计与各分项区间](../trail_evidence/{name}/summary.json)\n"
        )
        add(
            "按生成次序，前 25、50、75、100 趟的累计通过数依次为 "
            + "、".join(
                str(sum(x["success"] for x in rows[:k])) for k in (25, 50, 75, 100)
            )
            + "。仿真异常、数值发散、非有限值分别为 "
            + "、".join(
                str(r["errors"][k])
                for k in ("simulation_error", "divergence", "nonfinite")
            )
            + "。\n"
        )

        def span(values, decimal=2):
            return f"{min(values):.{decimal}f}–{max(values):.{decimal}f}"

        angles = [b["yaw"] for row in rows for b in row.get("bends", [])]
        pushes = [b for row in rows for b in row.get("pushes", [])]
        pads = [
            abs(e) for row in rows for pad in row.get("pads", []) for e in pad["errors"]
        ]
        add(
            f"实际起点横向范围 {span([s['y'] for s in cases], 3)} m，航向 {span([np.degrees(s['heading']) for s in cases])}°。全组已量到的车头转角 {span(angles, 1)}°，台阶高度 {span([s['stone'][2] * 1000 for s in cases], 1)} mm。最小障碍余量 {min(row['clearance'] for row in rows) * 100:.1f} cm。"
        )
        if pads:
            add(
                f"共记录 {len(pads)} 次轮轴过垫，最大绝对横向偏差 {max(pads) * 100:.1f} cm。"
            )
        add(
            f"通过恢复检查的 {len(pushes)} 次侧推，冲量绝对值 {span([abs(v['impulse']) for v in pushes])} N·s，恢复时间 {span([v['seconds'] for v in pushes], 3)} s（含连续稳定 0.5 s）。\n"
        )
        failed = [
            f"{x['index']}（{FAIL.get(x['reason'], x['reason'])}）"
            for x in rows
            if not x["success"]
        ]
        add(
            "失败回合从 0 开始编号，包括 " + "、".join(failed) + "。\n"
            if failed
            else "未出现失败。\n"
        )
    add("## 额外抗扰练习\n")
    add(
        "每个力级使用相同的 12 个平路与 12 个上坡练习，已在车上，以 2.85 m/s 滚动起步。双向随机横推持续 180 ms，恢复条件和观察窗口与山路一致。不同力级是配对数据，不能当作独立完整骑行。侧倾统计截至首次违规，因此大力级的峰值会接近 0.52 rad 的跌倒阈值。\n"
    )
    for path in sorted(root.glob("shock*/summary.json")):
        meta = json.loads((path.parent / "sweep.json").read_text())
        add(
            f"### {meta['policy']} · {meta['split']} · [逐次记录](../trail_evidence/{path.parent.name}/rows.jsonl)\n"
        )
        add(
            "| 横推 N | 冲量 N·s | 平路恢复 | 上坡恢复 | 峰值侧倾中位数 | 摔倒 |\n|---:|---:|---:|---:|---:|---:|"
        )
        for entry in json.loads(path.read_text()):
            add(
                f"| {entry['N']} | {entry['N'] * 0.18:.2f} | {entry['flat']}/12 | {entry['hill']}/12 | {entry['roll_median']:.2f}° | {entry['falls']}/24 |"
            )
        add("")
    add(
        "[选线对照](../trail_evidence/decisions.json) · [末段接踏练习](../trail_evidence/contact/outcomes.jsonl) · [下车练习](../trail_evidence/stand/outcomes.jsonl) · [接踏压力](../trail_evidence/pressure/outcomes.jsonl) · [阻尼](../trail_evidence/damping/outcomes.jsonl) · [训练轨迹配对](../trail_evidence/tail/outcomes.jsonl)\n"
    )
    return "\n".join(lines)


if __name__ == "__main__":
    (ROOT / "docs/trail-results.md").write_text(render(ROOT / "trail_evidence"))
