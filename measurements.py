"""Print the scorecard for every stored batch as Markdown (Chinese)."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FOLDERS = [
    ("滚动练习", "rolling"),
    ("首轮训练", "train"),
    ("首轮验证", "validation"),
    ("首轮标准", "test"),
    ("首轮扩展", "stress"),
    ("二轮训练", "train2"),
    ("二轮验证", "validation2"),
    ("二轮复核", "paired"),
    ("二轮标准", "test2"),
    ("二轮扩展", "stress2"),
    ("三轮训练", "train3"),
    ("三轮验证", "validation3"),
    ("最终标准", "test3"),
    ("最终扩展", "stress3"),
    ("最终滚动练习", "rolling3"),
]
PHASES = ("mount", "speed", "course", "avoid", "trick", "stop")
REASONS = {
    "gate": "漏门",
    "fall": "摔倒",
    "joint_angle": "角度超限",
    "joint_speed": "转速超限",
    "collision": "碰撞",
    "push_off": "接踏前移动过远",
    "recovery": "双脚恢复不足",
    "one_foot": "单脚驱动不足",
    "speed": "持续速度不足",
    "short": "距离不足",
    "boundary": "出界",
    "narrow": "窄道越界",
    "pedaling": "有效踩踏不足",
    "dismount": "下车未站稳",
    "braking": "制动不足",
    "support": "骑行撑地",
}


def ratio(r):
    return f"{r['wins']}/{r['n']}"


def interval(r):
    return "–".join(f"{n:.1%}" for n in r["ci"])


def batches():
    for label, folder in FOLDERS:
        stats = json.loads((ROOT / "evidence" / folder / "summary.json").read_text())
        for name, r in stats.items():
            yield f"[{label}](../evidence/{folder}/summary.json) · {name}", r


def main():
    print("# 逐批成绩\n")
    print(
        "由 `python measurements.py` 从记录生成。每个链接都有完整统计及分难度、分阶段区间。[核验脚本](../verify.py)可从逐回合数据重算。"
    )
    print("\n## 全程成绩\n")
    print(
        "每项给出次数、成功率及 Wilson 95% 区间。后三个均值分别是计分截止时的路线距离、最长连续离地骑行时长、平地合格高速的最长连续时长，均包含失败。滚动练习单独计分。\n"
    )
    print(
        "| 批次与策略 | 通过 | 成功率 | 95% 区间 | 距离 m | 骑行 s | 高速 s | 首个失败 |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|---|")
    errors = {}
    for label, r in batches():
        for k, v in r["errors"].items():
            errors[k] = errors.get(k, 0) + v
        why = (
            "、".join(f"{REASONS.get(k, k)} {n}" for k, n in r["failures"].items())
            or "无"
        )
        print(
            f"| {label} | {ratio(r)} | {r['rate']:.1%} | {interval(r)} | {r['distance']:.1f} | {r['riding']:.2f} | {r['fast']:.2f} | {why} |"
        )
    print(
        f"\n全部批次中，求解发散 {errors['divergence']} 次，非有限数 {errors['nonfinite']} 次，运行异常 {errors['simulation_error']} 次。"
    )
    print("\n## 分阶段与路线难度\n")
    print(
        "未到达某阶段也计入该阶段分母。避障先于最后一道门，单脚动作与后段赛门有重叠。较难组的坡度超过 3.45% 或第一弯横向幅度超过 2.38 m。滚动练习无坡无门，跳过分组。\n"
    )
    print(
        "| 批次与策略 | 上车 | 高速 | 赛道 | 避障 | 单脚及恢复 | 停车下车 | 常规 | 较难 |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for label, r in batches():
        if "phases" not in r:
            continue
        row = [label] + [ratio(r["phases"][k]) for k in PHASES]
        row.extend(
            ratio(r["difficulty"][k]) if k in r["difficulty"] else "—"
            for k in ("moderate", "hard")
        )
        print("| " + " | ".join(row) + " |")
    print("\n## 两组最终验收的分项区间\n")
    print("| 组别 | 指标 | 通过 | 成功率 | 95% 区间 |")
    print("|---|---|---:|---:|---:|")
    for label, r in batches():
        if "test3/" not in label and "stress3/" not in label:
            continue
        for key, n in zip(
            PHASES + ("moderate", "hard"),
            (
                "上车",
                "高速",
                "赛道",
                "避障",
                "单脚及恢复",
                "停车下车",
                "常规全程",
                "较难全程",
            ),
            strict=True,
        ):
            g = r["phases"][key] if key in PHASES else r["difficulty"][key]
            print(f"| {label} | {n} | {ratio(g)} | {g['rate']:.1%} | {interval(g)} |")


if __name__ == "__main__":
    main()
