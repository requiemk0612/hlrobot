# G1 自主骑车 · 233 米路线

[返回山路版首页](README.md) · 这里保留早期赛道的独立结果和复现步骤。

一台 29 关节的 Unitree G1 在车旁静止扶车，自己跨上低跨梁自行车，用双脚驱动、双手转向，在约 233 m 的路线上完成持续高速、八门、上下坡、连续弯、窄道、动静障碍与低附着路段。平地特技选择连续单脚驱动并重新接踏，最后反向踩踏制动，下车扶稳 3 秒。每次从头到尾只运行同一个控制器。

[交互回放与接触记录](media/index.html) · [完整视频](media/ride.mp4) · [实验成绩](docs/measurements.md) · [物理与控制](docs/method.md) · [失败分析与版本选择](docs/experiments.md) · [验收协议](docs/protocol.md) · [来源和许可](docs/sources.md)

## 验收结果

冻结版本 `77d561b` 的 [smooth 控制器](evidence/frozen3.json) 在两组未见场景中均通过预设的 90% 验收线。每组都用独立主种子一次抽取 100 条路线，未剔除失败。前两轮用于开发的结果完整保留，未计入本轮。

| 场景 | 全程通过 | Wilson 95% 区间 | 常规路线 | 较难路线 | 平均沿路距离 | 平均连续骑行 |
|---|---:|---:|---:|---:|---:|---:|
| [标准](evidence/test3/summary.json) | **95/100** | 88.8%–97.8% | 41/43 | 54/57 | 232.7 m | 69.10 s |
| [扩大起步偏差并降低抓地力](evidence/stress3/summary.json) | **94/100** | 87.5%–97.2% | 39/42 | 55/58 | 233.0 m | 69.58 s |

两组各 100 次完成上车、持续高速、路线与避障。单脚驱动并恢复分别通过 95 次和 97 次。停车下车分别通过 95 次和 94 次。标准组 5 次失败都来自双脚重新接踏后未能连续稳定 3 秒，扩展组有 3 次同类失败和 3 次下车时摔倒。两组均无仿真异常或数值发散。

按实际生成顺序，前 25、50、75、100 条的累计成功数分别为标准组 23、46、71、95，扩展组 24、46、70、94。在第 50、75、100 条这三个检查点，累计比例都在 92%–95% 之间，说明当前分布下样本表现较稳定。置信区间下限均低于 90%，尚不能断言总体成功率必然超过 90%。

在相同的 20 个滚动练习起点上，完整控制通过 20/20，平均 92.4 m、踏板净功 1180.5 J。抬脚滑行通过 0/20，平均 42.5 m、净功约 −0.01 J。关掉全部控制通过 0/20，平均 0.6 m 触发关节角超限。这个对照将踩踏带来的增速与初始惯性区分开。

## 已验证的范围

以下数字来自仿真。车轮是 70 mm 宽的平底圆柱体，低速时有明显的被动恢复力矩。车辆有低跨梁、小靠背和固定齿比，观测没有噪声或延迟。控制器能提前看见路面与视距内障碍。没有试过真实机器人、圆截面公路胎或任意道路。

每项都用全部回合作分母，违规触地、漏门、碰撞、越界、超限和仿真异常都算失败。标准组横向偏移 ±0.45 m、航向 ±0.055 rad、初始车倾 ±0.006 rad、曲柄相位 ±0.40 rad。扩展组把这四个范围放大 1.6 倍，低附着段摩擦系数从 0.60–0.92 降至 0.375–0.575。路线族和障碍运动规律按组隔离。

通过的 189 次骑行平均约 233.6 m。每次都曾有力矩指令达到限幅值，峰值关节速度最高约为限制的 39%。扩展组中最小障碍余量只有约 2.9 cm，不能据此推断实车有足够安全余量。

## 本地运行

以下命令在仓库根目录执行。已验证环境为 Linux x86-64、Python 3.12.16、MuJoCo 4.2.0、NumPy 2.6.0、G++ 15.2.0。物理模拟每步 1 ms，控制 500 Hz。默认无界面运行。代码和模型均随仓库提供，不依赖参考项目。首次导入时会编译 C++17 的仿真循环，需安装 g++。已配置好环境时可以跳过建环境步骤。

```sh
uv venv --python 3.12
uv pip install -r requirements.txt
.venv/bin/python - <<'PY'
import mujoco as mj
m = mj.MjModel.from_xml_path("demo.xml")
d = mj.MjData(m)
mj.mj_step(m, d)
assert d.time > 0
print(mj.__version__, d.time)
PY
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python verify.py
```

demo.xml 只检查安装。真正的 G1 与自行车在 [scene.py](hl/scene.py) 中构造。verify.py 重新生成各批初始状态、检查划分与冻结文件、从逐回合记录复算统计，不重跑验收。完整 Git 历史可用时加 `--history`，还会检查每个历史版本的源码哈希。加 `--replay-failures` 可逐条核验最终两组全部 11 次失败的轨迹与指标。用 `.venv/bin/python measurements.py` 可重新生成成绩表。

## 看一条成功和一条失败

重放按分组目录和从零开始的回合序号定位。程序使用记录中的实际参数重新积分，并检查整条采样轨迹的哈希和全部得分。不同平台或编译器的浮点差异可能使严格比对失败。若出现回放不一致，应先比对清单中的依赖和编译器。

```sh
.venv/bin/python -m hl.experiment replay evidence/test3 0 --out runs/ride.npz
.venv/bin/python -m hl.experiment replay evidence/test3 2 --out runs/recovery.npz
.venv/bin/python -m hl.experiment replay evidence/stress3 29 --out runs/exit.npz
.venv/bin/python -m hl.experiment replay evidence/stress 0 --out runs/fall.npz
.venv/bin/python -m hl.experiment replay evidence/train 1 --policy no_roll --out runs/no-roll.npz
.venv/bin/python -m hl.experiment replay evidence/stress2 5 --out runs/dismount.npz
```

视频导出为可选步骤，需 EGL 或 Mesa。安装 Droid Sans Fallback 可以显示中文标记，缺少字体时会用英文。界面显示时间、路线距离和车架沿路速度的大小。下方两个圆点表示当帧左右脚有无接触力，rpm 是曲柄转速。计分检查完整的 1 kHz 数据，视频只抽取 24 帧每秒。

```sh
uv pip install -r requirements-render.txt
.venv/bin/python replay.py runs/ride.npz runs/ride.mp4 --fps 24
.venv/bin/python replay.py runs/ride.npz runs/pose.png --start 55
.venv/bin/python replay.py runs/fall.npz runs/failure.mp4
.venv/bin/python replay.py runs/recovery.npz runs/recovery.mp4 --start 56 --fps 20
.venv/bin/python telemetry.py runs/ride.npz runs/recovery.npz --out runs/index.html
```

用浏览器直接打开 [media/index.html](media/index.html) 即可查看已生成的成功与失败对照。若重新导出，打开 runs/index.html。第 0 号成功回合行驶 233.73 m，持续高速 5.827 s，单脚计分窗内净功 113.0 J。第 2 号失败回合在 60.698 s 时左脚接触中断了 1 ms。右脚回到踏板后最长连续恢复只有 2.59 s。视频帧率不足以直接显示这次短暂中断，接触时间轴保留了这一事件。

## 批量实验

实验目录必须是新路径。省略 `--seed` 时使用系统熵并记录主种子。只要指定相同种子、分组和样本量，就可以在开发阶段做配对比较。`-j` 为进程数，内存较少时可以减小。下例中的验证与测试使用各自的独立随机流。

```sh
PY=.venv/bin/python
$PY -m hl.experiment run runs/train --split train3 -n 12 --policies straight rider steady smooth --search 2 -j 8
$PY -m hl.experiment run runs/validation --split validation3 -n 50 --policies settle smooth --against runs/train -j 8
$PY -m hl.experiment run runs/rolling --rolling -n 20 --policies smooth coast disabled -j 8
```

新验收需要先冻结当前代码，测试命令自动从系统熵生成 100 个新回合。执行两组之间不要改代码、环境或提交版本。原记录的冻结文件仅对应原提交，历史结果可直接用上方 `verify.py` 核验。重新抽取同组测试属于相同路线族上的复现实验。如果参考测试结果修改了策略，须另留新路线族和障碍模式进行验收。

```sh
PY=.venv/bin/python
mkdir -p runs
$PY -m hl.experiment freeze runs/lock.json
$PY -m hl.experiment test runs/test runs/lock.json --split test3 -j 8 --against evidence/*/ runs/train runs/validation runs/rolling
$PY -m hl.experiment test runs/stress runs/lock.json --split stress3 -j 8 --against evidence/*/ runs/train runs/validation runs/rolling runs/test
```

[实验程序](hl/experiment.py)将配置、版本、主种子和参数写入 manifest.json，将初始位姿、速度和预检查写入 scenarios.jsonl，逐回合指标与采样哈希写入 episodes.jsonl，分组统计写入 summary.json。完整运动状态可按需重放。策略主体见 [policy.h](hl/policy.h)，传感与采样见 [core.cpp](hl/core.cpp)，独立判分见 [judge.py](hl/judge.py)。
