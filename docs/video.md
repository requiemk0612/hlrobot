# 《G1 山路骑行》制作记录

[成片](../media/G1-trail.mp4) · [封面](../media/G1-trail.jpg) · [配套推文](tweet.txt) · [交互回放](../media/summit/index.html) · [返回首页](../README.md)

36 秒，1920 × 1080，30 帧/秒，H.264 与 AAC 立体声。片头的高速画面先预览骑行效果，随后切回上车。主线来自 [test3 第 11 号](../trail_evidence/test3/results.jsonl)的一趟连续仿真，模拟时长 172.042 秒，沿路行驶 445.85 米。选这趟是因为两次反向转弯都超过 130°，台阶也接近设定上限。它只占标准组的一票。

| 片中时间 | 看点 | 核对方法 |
|---|---|---|
| 0–8 秒 | 车旁起步、曲柄特写、平路加速 | 车架沿路速度连续 5.99 秒达到 6 m/s 以上 |
| 8–16 秒 | 左转、绿灯选线、横移开口 | 车头累计转向 130.9°，荧光线画出车架最近走过的路径 |
| 16–20 秒 | 换灯对照，画面标为训练 | 两个镜头使用相同相机轨迹。后轮过线时的横向位置分别为 −0.913 m 和 −1.573 m |
| 20–26 秒 | 上坡时侧推、上台阶、落地 | 橙色箭头只在躯干受到侧推时出现，力为 12.1 N。台阶高 48.97 mm，两轮在台面连续承载 2.168、2.736 秒 |
| 26–34 秒 | 反向右转、单脚蹬踏、停车下车 | 车头转向 131.1°，单脚有效段 3.499 秒，计分窗内脚踏净功 42.22 J |
| 34–36 秒 | 扶车站稳与全程统计 | 站稳 3 秒才计成功。片尾显示标准与压力两组各 100 趟的独立结果 |

分屏来自[训练集 transfer 的第 0 号](../trail_evidence/transfer/scenarios.jsonl)。[对照程序](../trail/compare.py)从静止重新模拟两遍，只切换第一对感应垫的亮灯方向。控制器在距路障 21 米时才收到灯位。此前 47,727 个采样点完全一致。[两次过线数据](../media/summit/choice.json)相减得到 65.95 厘米。这个对照不计入正式成绩。

镜头直接读取每毫秒保存的仿真姿态，按镜头表变速取样。短片用荧光黄绿车架，交互版保留青绿车架。镜头、光照、树木、材质和标注只影响显示。配乐为本片生成的电子器乐曲，混音提升 2.1 dB，末尾淡出 0.9 秒。

## 重制短片

先按[首页](../README.md)安装基础环境。视频使用 Linux 上的 EGL 或 Mesa。字幕字体路径列在 [reel.py](../trail/reel.py) 的 `FACES` 中，需安装 Droid Sans Fallback、URW Base 35 和 DejaVu。下面的命令从成片复制已混好的 AAC 音轨，不需要另下素材。不要将输出路径与输入视频设为同一个文件。

```sh
uv pip install -r requirements-render.txt
export OPENBLAS_NUM_THREADS=1
PY=.venv/bin/python
$PY -m trail.experiment replay trail_evidence/test3 11 runs/trail/demo3.npz
$PY -m trail.cinema runs/trail/demo3.npz runs/reel/full --width 1920 --jobs 4
$PY -m trail.reel runs/trail/demo3.npz runs/reel/full media/G1-trail.mp4 runs/reel/remix.mp4
```

[分镜与相机](../trail/cinema.py)中的 `CUTS` 给出各镜头在成片中的结束时间与仿真起止时间。先用 `--preview` 生成每半秒的抽帧，再给合成命令加 `--proof` 并将最后一个参数改为目录，可以快速检查字幕。正式编码需要全部 1,080 帧，分屏的 120 帧各保存两张图。

## 全程和对照

[完整回放](../media/summit/ride.mp4)覆盖从起步到站稳的全过程，依照路段变速，右上角标出倍速。以下命令将视频和离线播放页写入同一目录。图表跟随 24 帧/秒的画面，判分仍用 1 kHz 数据。如需一倍速全程，另用 `trail.render` 的 `--mode realtime` 输出单独视频。

```sh
PY=.venv/bin/python
mkdir -p runs/summit
$PY -m trail.render runs/trail/demo3.npz runs/summit/ride.mp4 --mode tour --fps 24
$PY -m trail.compare runs/summit/choice.mp4
$PY -m trail.wind trail_evidence/shock3 runs/summit/wind.mp4
$PY -m trail.failure trail_evidence/test3 2 runs/summit/recovery.mp4
$PY -m trail.failure trail_evidence/test3 52 runs/summit/solo.mp4
$PY -m trail.failure trail_evidence/test3 33 runs/summit/speed.mp4
$PY -m trail.player runs/trail/demo3.npz test3 11 runs/summit/index.html
```

[上坡横推对照](../media/summit/wind.mp4)来自额外练习，初速 2.85 m/s，同一位置对躯干施力 180 毫秒。32 N 时 24/24 恢复，45 N 时 12/24，60 N 时 0/24。[结果](../trail_evidence/shock3/summary.json)只能说明这组滚动练习的表现。
