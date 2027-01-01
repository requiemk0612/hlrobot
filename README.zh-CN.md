# G1 山路骑行

[English](README.md) | **简体中文**

让 Unitree G1 从车旁静止起步，靠双脚蹬踏加速、双手转向，连续骑完约 445 米山路，再刹停、下车、扶稳。整趟只用一套启发式控制器，运行在 MuJoCo 中。

[![G1 骑行仿真短片封面](media/G1-trail.jpg)](media/G1-trail.mp4)

[36 秒精华](media/G1-trail.mp4) · [交互回放](media/summit/index.html) · [全程视频](media/summit/ride.mp4) · [逐项成绩](docs/trail-results.md) · [控制原理](docs/trail-method.md) · [判分规则](docs/trail-protocol.md) · [来源和许可](docs/sources.md)

**先看第 16 秒。** 两次用相同的初态、路况和侧推，只把第一组灯从左边换到右边。两条轨迹在亮灯前完全一致，后轮过线位置却相差 **66 厘米**。[训练对照数据](media/summit/choice.json)单独保存。其余镜头都来自标准组第 11 号成功回合，包含两次约 131° 的反向转弯、穿过横移路障和越过 49 毫米直角台阶。短片经过剪辑和变速。[制作说明](docs/video.md)列出镜头和复现命令。

在本地浏览器打开 `media/summit/index.html`，点击章节或曲线即可查看拐弯时的车头方向、轮胎过坎时的载荷和单脚骑行时的踏板力。离线播放需要保留同目录下的视频。

## 骑完了多少趟

第三轮先在 40 条验证路线上配对比较，再[冻结](trail_evidence/frozen3.json)同一个 `transfer` 控制器，分别抽取两组独立的新路线。**标准组 89/100，未达到预定的 90/100。** 压力组单列。两组的路线、灯序与扰动不同，不能据此判断压力越大越容易通过。

| 组别 | 全程通过 | Wilson 95% 区间 | 普通 | 高难 | 平均沿程距离 | 平均连续骑行 |
|---|---:|---:|---:|---:|---:|---:|
| [标准组](trail_evidence/test3/results.jsonl) | **89/100** | 81.4%–93.7% | 19/25 | 70/75 | 438.5 m | 154.39 s |
| [压力组](trail_evidence/stress3/results.jsonl) | **96/100** | 90.2%–98.4% | 27/27 | 69/73 | 443.4 m | 156.92 s |

弯角至少 122° 或台阶至少 45 mm 归入高难。压力组把起步横向、航向、侧倾和曲柄偏差范围扩大到 1.6 倍，低附着段摩擦系数除以 1.6，侧推从 12–22 N 提至 23–32 N。均值包含失败回合，进度在首次违规时截止。

**最难的是把脚放回去。** 标准组 99 趟、压力组 100 趟通过了两道大弯、五组障碍、三次亮灯选线、上下坡、侧推和台阶。标准组有 9 趟、压力组有 4 趟在单脚骑行后无法保持双脚连续接踏 3 秒。其余两次失败都来自标准组。两组均无仿真异常或数值发散。

| 失败回放 | 发生了什么 | 判据 |
|---|---|---|
| [#2 双脚重新接踏](media/summit/recovery.mp4) | 最长连续 2.663 秒 | 至少 3 秒 |
| [#52 单脚驱动](media/summit/solo.mp4) | 抬脚超过 3 秒，有效区间净功最多 15.98 J | 至少 42 J |
| [#33 高速段](media/summit/speed.mp4) | 车轮失载打断计时，最长连续 4.31 秒 | 平路沿程速度至少 6 m/s，满足接触等条件连续 5 秒 |

[早期 233 米路线](CITY.md)的标准组与扩展组分别为 95/100、94/100。该任务和山路的赛道、控制器与判据不同，成绩分开保留。山路前两轮已转为开发记录，见[全部实验](docs/trail-results.md)。

## 如何控制

借鉴 Jiayi Weng 的 *Beating Neural Nets with Code*，先从失败轨迹找出最早偏离的物理量，再直接修改控制代码，用相同起点对照和新样本复查。比如，转弯时根据弯道曲率、车身方向和侧倾调整双手的位置。碰到横移路障时，根据开口当前的位置、速度和运动频率，估计车到时开口会在哪里。

控制器每 2 毫秒向 G1 的 29 个关节输出力矩。手、脚、车座靠接触传力，没有固定绑点、车把电机或车轮助力。物理仿真每步 1 毫秒。早期同一批 16 条山路中，完整控制通过 15 趟，关掉主动踩踏或转向都通过 0 趟。[对照数据](trail_evidence/controls/summary.json)

**范围限定在仿真。** 车架为低跨梁，使用固定齿比和 70 mm 宽平底轮胎，低速时轮胎能提供明显的被动恢复力矩。路面和视距内障碍由无噪声的几何观测提供。障碍侵入车或人体包围体即判失败，未模拟碰撞后的运动。尚未验证相机感知、圆剖面轮胎、松散路面或实机骑行。

## 从哪里读源码

| 想看什么 | 入口 |
|---|---|
| G1 和自行车的物理模型 | [基础模型](hl/scene.py) · [山路场景](trail/world.py) · [模型改动](docs/method.md) |
| 手脚怎样协同 | [基础动作与反馈](hl/policy.h) · [山路控制](trail/policy.h) · [策略参数](trail/experiment.py) |
| 如何随机出题 | [弯道、障碍、初态与扰动](trail/course.py) · [灯位](trail/signals.py) |
| 如何逐毫秒判分 | [物理循环](trail/sim.cpp) · [阈值](trail/rules.py) · [判分器](trail/judge.py) |
| 如何复查数据 | [冻结记录](trail_evidence/frozen3.json) · [所有批次](trail_evidence) · [核验程序](trail/verify.py) |
| 如何重制视频 | [镜头表](trail/cinema.py) · [字幕与编码](trail/reel.py) · [同步播放器](trail/player.py) |

## 本地复现

在仓库根目录执行。已验证 Linux x86-64、Python 3.12.16、MuJoCo 4.2.0、NumPy 2.6.0、G++ 15.2.0。需有 Git 和支持 C++17 的 g++，首次运行会本地编译。仿真和核验默认无界面，模型随项目提供。已有环境可跳过前两行。

```sh
uv venv --python 3.12
uv pip install -r requirements.txt
PY=.venv/bin/python
export OPENBLAS_NUM_THREADS=1
$PY -m unittest discover -s tests -v
$PY -m trail.checks
$PY -m trail.verify --replay-failures --jobs 4
```

核验会重建 814 个初态，检查种子、路线和障碍隔离，复算逐组统计，并重新积分第三轮全部 15 次失败。末行 `Standard ride criterion FAIL 0.89` 指标准组未达标。源码、依赖或轨迹校验不一致时，程序会报错退出。Git 完整仓库还会比对历史源码，浅克隆可用 `--no-history`，解压包默认只省略历史 Git 对象核对。严格回放可能受浮点平台与编译器差异影响。

以下命令按从零开始的编号重放一次成功、一次失败，再用新训练路线成对比较两版控制器。批量输出须使用新目录，默认从系统熵生成并记录主种子，可用 `--seed` 指定。

```sh
PY=.venv/bin/python
$PY -m trail.experiment replay trail_evidence/test3 11 runs/trail/demo3.npz
$PY -m trail.experiment replay trail_evidence/test3 2 runs/trail/recovery.npz
$PY -m trail.experiment run runs/example --split train3 --count 8 --policies phased transfer --jobs 4
```

每个批次的 `manifest.json` 保存版本、依赖、主种子和策略参数，`scenarios.jsonl` 保存初态和路线，`results.jsonl` 与 `summary.json` 保存逐趟结果与统计。用 `.venv/bin/python -m trail.tables` 从记录重建[成绩表](docs/trail-results.md)。
