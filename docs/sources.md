# 来源与边界

* 本地 blog-beating-neural-nets/index.html，SHA256 0e4f721c2496059770f4b33ad3fe07efc584d70e6692fa5a971a0cfd57c66143。阅读 Heuristic Learning、Atari and MuJoCo、Robotics 和附录 A.1–A.4（含转笔）。每轮先从轨迹解释失误，再直接改策略代码，保留逐回合对照。
* beating-neural-nets @ bbf62bc062c414a93d293769867ca0a9adfae2ae。unitree/365b.py 用初始高度和朝向确定 48 拍循环的起点，八个 22 关节姿态各占六拍。unitree/eval.py 每拍 20 ms，子步数为 round(0.02/dt)，逐步检查笔与手接触、笔的最低点和水平投影的带符号转角。固定腕部的条件不能沿用。env/lbg_halfcheetah.py 用基频和二次谐波给出目标角，PD 根据角度、角速度修正，可分半周期推进相位，用交叉熵法选择精英再更新均值方差。在线多步模拟是独立选项。env/mujoco_eval.py 按任务及种子核对回报、步数、终止原因，配对比较同一起点。
* revo3-heuristic-learning @ 02a6f6889383f280f6ab8ff1b3fbbaef496f2983 的 README.md 和 minimal.py 展示了如何从实验中提取正弦、余弦组成的周期运动。这里选用实测曲柄相位。
* [Thinking Faster](https://github.com/By-Crux/thinking-faster/tree/3bc51c4efff2cfc3bd25a9d521d69f2e19c63fdc/code) 提供了 Python 3.12、uv 和 MuJoCo Menagerie 的 G1 模型版本及加载路径参考。自行车、控制器、路线与判分独立实现。参考文件限于 code/README.md、code/pyproject.toml、rider.py 的 G1_XML 路径和 paper/sections/03-task.tex 的赛题描述。其 3 m/s 滚动出发、40 m 三门绕桩无需解决静止换支撑和停车。本项目增加自主上下车、持续高速、长距离变坡、多门窄道、动态障碍与抓地变化、单脚做功和重新接踏，须在未见布局中一次连续完成。不同任务的百分比不能换算为直接胜率。
* assets/g1/g1.xml、README.md 和 LICENSE 来自 [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/cda5236f98383f6fbaa4820c6b18dba892cd087f/unitree_g1)，BSD-3-Clause。计分模型使用运动链、关节范围和惯性数据。速度及更保守的踝、腰额定力矩取自 [Unitree G1 29DOF URDF](https://github.com/unitreerobotics/unitree_ros/blob/aba18f45d1bc4398b9e78293c63f4e2e6c520b71/robots/g1_description/g1_29dof_rev_1_0.urdf)，SHA256 c0ae739c640c3e2c00d1bdd8810b5d6e59601487bd1a3995859f9543269ee5c8。软接触参数参照 [MuJoCo 建模指南](https://mujoco.readthedocs.io/en/stable/modeling.html#solver-parameters)。

回放用的 [display](../assets/g1/display) 来自同一 Menagerie 提交的 35 个 STL 文件，经 [simplify_meshes.py](../simplify_meshes.py) 用 fast-simplification 0.2.0 减面，遵循[原许可](../assets/g1/LICENSE)。不参与动力学或判分。仓库已包含回放模型，常规运行无需下载。若需重建，可用以下命令从相同提交取原件。

```sh
uv pip install fast-simplification==0.2.0
.venv/bin/python -m hl.meshes
.venv/bin/python simplify_meshes.py
```
