# 逐批成绩

由 `python measurements.py` 从记录生成。每个链接都有完整统计及分难度、分阶段区间。[核验脚本](../verify.py)可从逐回合数据重算。

## 全程成绩

每项给出次数、成功率及 Wilson 95% 区间。后三个均值分别是计分截止时的路线距离、最长连续离地骑行时长、平地合格高速的最长连续时长，均包含失败。滚动练习单独计分。

| 批次与策略 | 通过 | 成功率 | 95% 区间 | 距离 m | 骑行 s | 高速 s | 首个失败 |
|---|---:|---:|---:|---:|---:|---:|---|
| [滚动练习](../evidence/rolling/summary.json) · no_pedals | 0/20 | 0.0% | 0.0%–16.1% | 41.9 | 16.00 | 0.00 | 距离不足 20 |
| [滚动练习](../evidence/rolling/summary.json) · off | 0/20 | 0.0% | 0.0%–16.1% | 0.6 | 0.22 | 0.00 | 角度超限 20 |
| [滚动练习](../evidence/rolling/summary.json) · rider | 20/20 | 100.0% | 83.9%–100.0% | 92.1 | 16.00 | 10.07 | 无 |
| [首轮训练](../evidence/train/summary.json) · candidate_0 | 12/12 | 100.0% | 75.8%–100.0% | 233.6 | 67.48 | 5.80 | 无 |
| [首轮训练](../evidence/train/summary.json) · candidate_1 | 11/12 | 91.7% | 64.6%–98.5% | 232.1 | 69.17 | 5.76 | 双脚恢复不足 1 |
| [首轮训练](../evidence/train/summary.json) · no_bank | 12/12 | 100.0% | 75.8%–100.0% | 233.6 | 68.14 | 5.81 | 无 |
| [首轮训练](../evidence/train/summary.json) · no_pressure | 0/12 | 0.0% | 0.0%–24.2% | 87.0 | 25.19 | 0.00 | 持续速度不足 12 |
| [首轮训练](../evidence/train/summary.json) · no_roll | 0/12 | 0.0% | 0.0%–24.2% | 102.6 | 28.61 | 4.78 | 碰撞 1、摔倒 11 |
| [首轮训练](../evidence/train/summary.json) · rider | 12/12 | 100.0% | 75.8%–100.0% | 233.6 | 68.28 | 5.81 | 无 |
| [首轮训练](../evidence/train/summary.json) · straight | 0/12 | 0.0% | 0.0%–24.2% | 40.3 | 14.94 | 1.08 | 出界 8、摔倒 1、漏门 3 |
| [首轮验证](../evidence/validation/summary.json) · mild | 32/32 | 100.0% | 89.3%–100.0% | 233.5 | 69.58 | 5.79 | 无 |
| [首轮验证](../evidence/validation/summary.json) · rider | 31/32 | 96.9% | 84.3%–99.4% | 229.7 | 67.08 | 5.79 | 漏门 1 |
| [首轮标准](../evidence/test/summary.json) · mild | 100/100 | 100.0% | 96.3%–100.0% | 233.5 | 69.59 | 5.80 | 无 |
| [首轮扩展](../evidence/stress/summary.json) · mild | 78/100 | 78.0% | 68.9%–85.0% | 188.9 | 56.33 | 4.71 | 摔倒 10、转速超限 1、接踏前移动过远 9、双脚恢复不足 2 |
| [二轮训练](../evidence/train2/summary.json) · lift | 13/16 | 81.2% | 57.0%–93.4% | 217.7 | 64.88 | 5.50 | 摔倒 2、双脚恢复不足 1 |
| [二轮训练](../evidence/train2/summary.json) · mild | 11/16 | 68.8% | 44.4%–85.8% | 160.6 | 48.16 | 3.97 | 摔倒 5 |
| [二轮训练](../evidence/train2/summary.json) · secure | 13/16 | 81.2% | 57.0%–93.4% | 232.3 | 68.99 | 5.88 | 摔倒 2、双脚恢复不足 1 |
| [二轮验证](../evidence/validation2/summary.json) · balanced | 33/36 | 91.7% | 78.2%–97.1% | 232.4 | 68.68 | 5.83 | 摔倒 1、双脚恢复不足 2 |
| [二轮验证](../evidence/validation2/summary.json) · steady | 34/36 | 94.4% | 81.9%–98.5% | 232.4 | 69.07 | 5.83 | 双脚恢复不足 2 |
| [二轮复核](../evidence/paired/summary.json) · clear | 37/40 | 92.5% | 80.1%–97.4% | 229.5 | 68.38 | 5.80 | 漏门 1、双脚恢复不足 2 |
| [二轮复核](../evidence/paired/summary.json) · steady | 39/40 | 97.5% | 87.1%–99.6% | 230.4 | 68.61 | 5.80 | 漏门 1 |
| [二轮标准](../evidence/test2/summary.json) · steady | 88/100 | 88.0% | 80.2%–93.0% | 228.4 | 67.17 | 5.78 | 摔倒 2、漏门 2、双脚恢复不足 7、持续速度不足 1 |
| [二轮扩展](../evidence/stress2/summary.json) · steady | 85/100 | 85.0% | 76.7%–90.7% | 231.5 | 68.55 | 5.80 | 摔倒 9、漏门 1、双脚恢复不足 5 |
| [三轮训练](../evidence/train3/summary.json) · settle | 11/12 | 91.7% | 64.6%–98.5% | 232.1 | 69.19 | 5.80 | 双脚恢复不足 1 |
| [三轮训练](../evidence/train3/summary.json) · smooth | 12/12 | 100.0% | 75.8%–100.0% | 233.6 | 69.99 | 5.80 | 无 |
| [三轮训练](../evidence/train3/summary.json) · steady | 10/12 | 83.3% | 55.2%–95.3% | 223.4 | 66.48 | 5.80 | 摔倒 1、漏门 1 |
| [三轮验证](../evidence/validation3/summary.json) · settle | 46/50 | 92.0% | 81.2%–96.8% | 229.5 | 68.54 | 5.75 | 双脚恢复不足 3、持续速度不足 1 |
| [三轮验证](../evidence/validation3/summary.json) · smooth | 48/50 | 96.0% | 86.5%–98.9% | 230.5 | 69.12 | 5.75 | 摔倒 1、持续速度不足 1 |
| [最终标准](../evidence/test3/summary.json) · smooth | 95/100 | 95.0% | 88.8%–97.8% | 232.7 | 69.10 | 5.80 | 双脚恢复不足 5 |
| [最终扩展](../evidence/stress3/summary.json) · smooth | 94/100 | 94.0% | 87.5%–97.2% | 233.0 | 69.58 | 5.78 | 摔倒 3、双脚恢复不足 3 |
| [最终滚动练习](../evidence/rolling3/summary.json) · coast | 0/20 | 0.0% | 0.0%–16.1% | 42.5 | 16.00 | 0.00 | 距离不足 20 |
| [最终滚动练习](../evidence/rolling3/summary.json) · disabled | 0/20 | 0.0% | 0.0%–16.1% | 0.6 | 0.22 | 0.00 | 角度超限 20 |
| [最终滚动练习](../evidence/rolling3/summary.json) · smooth | 20/20 | 100.0% | 83.9%–100.0% | 92.4 | 16.00 | 10.10 | 无 |

全部批次中，求解发散 0 次，非有限数 0 次，运行异常 0 次。

## 分阶段与路线难度

未到达某阶段也计入该阶段分母。避障先于最后一道门，单脚动作与后段赛门有重叠。较难组的坡度超过 3.45% 或第一弯横向幅度超过 2.38 m。滚动练习无坡无门，跳过分组。

| 批次与策略 | 上车 | 高速 | 赛道 | 避障 | 单脚及恢复 | 停车下车 | 常规 | 较难 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [首轮训练](../evidence/train/summary.json) · candidate_0 | 12/12 | 12/12 | 12/12 | 12/12 | 12/12 | 12/12 | 7/7 | 5/5 |
| [首轮训练](../evidence/train/summary.json) · candidate_1 | 12/12 | 12/12 | 12/12 | 12/12 | 11/12 | 11/12 | 6/7 | 5/5 |
| [首轮训练](../evidence/train/summary.json) · no_bank | 12/12 | 12/12 | 12/12 | 12/12 | 12/12 | 12/12 | 7/7 | 5/5 |
| [首轮训练](../evidence/train/summary.json) · no_pressure | 12/12 | 0/12 | 0/12 | 0/12 | 0/12 | 0/12 | 0/7 | 0/5 |
| [首轮训练](../evidence/train/summary.json) · no_roll | 12/12 | 9/12 | 0/12 | 2/12 | 0/12 | 0/12 | 0/7 | 0/5 |
| [首轮训练](../evidence/train/summary.json) · rider | 12/12 | 12/12 | 12/12 | 12/12 | 12/12 | 12/12 | 7/7 | 5/5 |
| [首轮训练](../evidence/train/summary.json) · straight | 12/12 | 1/12 | 0/12 | 0/12 | 0/12 | 0/12 | 0/7 | 0/5 |
| [首轮验证](../evidence/validation/summary.json) · mild | 32/32 | 32/32 | 32/32 | 32/32 | 32/32 | 32/32 | 14/14 | 18/18 |
| [首轮验证](../evidence/validation/summary.json) · rider | 32/32 | 32/32 | 31/32 | 31/32 | 31/32 | 31/32 | 14/14 | 17/18 |
| [首轮标准](../evidence/test/summary.json) · mild | 100/100 | 100/100 | 100/100 | 100/100 | 100/100 | 100/100 | 37/37 | 63/63 |
| [首轮扩展](../evidence/stress/summary.json) · mild | 82/100 | 81/100 | 81/100 | 81/100 | 79/100 | 78/100 | 19/24 | 59/76 |
| [二轮训练](../evidence/train2/summary.json) · lift | 15/16 | 15/16 | 15/16 | 15/16 | 14/16 | 13/16 | 6/8 | 7/8 |
| [二轮训练](../evidence/train2/summary.json) · mild | 12/16 | 11/16 | 11/16 | 11/16 | 11/16 | 11/16 | 5/8 | 6/8 |
| [二轮训练](../evidence/train2/summary.json) · secure | 16/16 | 16/16 | 16/16 | 16/16 | 15/16 | 13/16 | 6/8 | 7/8 |
| [二轮验证](../evidence/validation2/summary.json) · balanced | 36/36 | 36/36 | 36/36 | 36/36 | 34/36 | 33/36 | 15/16 | 18/20 |
| [二轮验证](../evidence/validation2/summary.json) · steady | 36/36 | 36/36 | 36/36 | 36/36 | 34/36 | 34/36 | 16/16 | 18/20 |
| [二轮复核](../evidence/paired/summary.json) · clear | 40/40 | 40/40 | 39/40 | 39/40 | 37/40 | 37/40 | 11/11 | 26/29 |
| [二轮复核](../evidence/paired/summary.json) · steady | 40/40 | 40/40 | 39/40 | 39/40 | 39/40 | 39/40 | 11/11 | 28/29 |
| [二轮标准](../evidence/test2/summary.json) · steady | 100/100 | 99/100 | 97/100 | 97/100 | 90/100 | 88/100 | 38/43 | 50/57 |
| [二轮扩展](../evidence/stress2/summary.json) · steady | 100/100 | 100/100 | 99/100 | 99/100 | 94/100 | 85/100 | 34/41 | 51/59 |
| [三轮训练](../evidence/train3/summary.json) · settle | 12/12 | 12/12 | 12/12 | 12/12 | 11/12 | 11/12 | 3/3 | 8/9 |
| [三轮训练](../evidence/train3/summary.json) · smooth | 12/12 | 12/12 | 12/12 | 12/12 | 12/12 | 12/12 | 3/3 | 9/9 |
| [三轮训练](../evidence/train3/summary.json) · steady | 12/12 | 12/12 | 11/12 | 11/12 | 11/12 | 10/12 | 3/3 | 7/9 |
| [三轮验证](../evidence/validation3/summary.json) · settle | 50/50 | 49/50 | 49/50 | 49/50 | 46/50 | 46/50 | 25/26 | 21/24 |
| [三轮验证](../evidence/validation3/summary.json) · smooth | 50/50 | 49/50 | 49/50 | 49/50 | 49/50 | 48/50 | 26/26 | 22/24 |
| [最终标准](../evidence/test3/summary.json) · smooth | 100/100 | 100/100 | 100/100 | 100/100 | 95/100 | 95/100 | 41/43 | 54/57 |
| [最终扩展](../evidence/stress3/summary.json) · smooth | 100/100 | 100/100 | 100/100 | 100/100 | 97/100 | 94/100 | 39/42 | 55/58 |

## 两组最终验收的分项区间

| 组别 | 指标 | 通过 | 成功率 | 95% 区间 |
|---|---|---:|---:|---:|
| [最终标准](../evidence/test3/summary.json) · smooth | 上车 | 100/100 | 100.0% | 96.3%–100.0% |
| [最终标准](../evidence/test3/summary.json) · smooth | 高速 | 100/100 | 100.0% | 96.3%–100.0% |
| [最终标准](../evidence/test3/summary.json) · smooth | 赛道 | 100/100 | 100.0% | 96.3%–100.0% |
| [最终标准](../evidence/test3/summary.json) · smooth | 避障 | 100/100 | 100.0% | 96.3%–100.0% |
| [最终标准](../evidence/test3/summary.json) · smooth | 单脚及恢复 | 95/100 | 95.0% | 88.8%–97.8% |
| [最终标准](../evidence/test3/summary.json) · smooth | 停车下车 | 95/100 | 95.0% | 88.8%–97.8% |
| [最终标准](../evidence/test3/summary.json) · smooth | 常规全程 | 41/43 | 95.3% | 84.5%–98.7% |
| [最终标准](../evidence/test3/summary.json) · smooth | 较难全程 | 54/57 | 94.7% | 85.6%–98.2% |
| [最终扩展](../evidence/stress3/summary.json) · smooth | 上车 | 100/100 | 100.0% | 96.3%–100.0% |
| [最终扩展](../evidence/stress3/summary.json) · smooth | 高速 | 100/100 | 100.0% | 96.3%–100.0% |
| [最终扩展](../evidence/stress3/summary.json) · smooth | 赛道 | 100/100 | 100.0% | 96.3%–100.0% |
| [最终扩展](../evidence/stress3/summary.json) · smooth | 避障 | 100/100 | 100.0% | 96.3%–100.0% |
| [最终扩展](../evidence/stress3/summary.json) · smooth | 单脚及恢复 | 97/100 | 97.0% | 91.5%–99.0% |
| [最终扩展](../evidence/stress3/summary.json) · smooth | 停车下车 | 94/100 | 94.0% | 87.5%–97.2% |
| [最终扩展](../evidence/stress3/summary.json) · smooth | 常规全程 | 39/42 | 92.9% | 81.0%–97.5% |
| [最终扩展](../evidence/stress3/summary.json) · smooth | 较难全程 | 55/58 | 94.8% | 85.9%–98.2% |
