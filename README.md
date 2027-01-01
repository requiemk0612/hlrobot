# G1 Mountain Trail Ride

**English** | [简体中文](README.zh-CN.md)

Starting from rest beside the bicycle, the Unitree G1 mounts, pedals up to speed, steers with both hands, and rides about 445 meters of mountain trail. It then brakes, dismounts, and holds the bike upright. A single heuristic controller handles the entire ride in MuJoCo.

[![G1 cycling in MuJoCo](media/G1-trail.jpg)](media/G1-trail.mp4)

[36-second highlights](media/G1-trail.mp4) · [Interactive replay](media/summit/index.html) · [Full ride](media/summit/ride.mp4) · [Results](docs/trail-results.md) · [Controller](docs/trail-method.md) · [Scoring](docs/trail-protocol.md) · [Sources and licenses](docs/sources.md)

**Skip to 0:16.** Two rides start under identical conditions, with the same terrain and lateral pushes. Only the first signal changes sides. The trajectories match exactly until the light comes on, yet the rear wheels cross the line **66 cm apart**. The [training comparison](media/summit/choice.json) is saved separately. The rest of the footage comes from successful standard ride #11, including two turns of about 131° in opposite directions, a laterally moving barrier, and a 49 mm square-edged step. The clip uses cuts and speed changes. See the [production notes](docs/video.md) for the shot list and commands.

Open `media/summit/index.html` in a local browser. Click a chapter or a point on a plot to inspect steering through a turn, tire loads over the step, or pedal forces during one-foot riding. Keep the video in the same directory for offline playback.

## How many rides did G1 complete?

In round three, we compared controllers on the same 40 validation routes, [froze](trail_evidence/frozen3.json) the `transfer` controller, and sampled two independent sets of fresh routes. **G1 completed 89/100 standard rides, short of the 90/100 target.** We report the stress test separately. The sets differ in routes, signal sequences, and disturbances, so the higher stress-test score does not show that stronger disturbances make the task easier.

| Set | Complete rides | 95% Wilson CI | Regular | Hard | Mean route progress | Mean continuous riding time |
|---|---:|---:|---:|---:|---:|---:|
| [Standard](trail_evidence/test3/results.jsonl) | **89/100** | 81.4%–93.7% | 19/25 | 70/75 | 438.5 m | 154.39 s |
| [Stress](trail_evidence/stress3/results.jsonl) | **96/100** | 90.2%–98.4% | 27/27 | 69/73 | 443.4 m | 156.92 s |

A route counts as hard if it includes a turn of at least 122° or a step of at least 45 mm. The stress test widens the initial ranges for lateral offset, heading, roll, and crank angle by a factor of 1.6, divides the friction coefficient on low-grip sections by 1.6, and increases lateral pushes from 12–22 N to 23–32 N. Averages include failed rides. Progress stops at the first violation.

**The hardest part was getting the foot back on the pedal.** G1 cleared both major turns, five obstacle groups, three signal-based route choices, the climbs and descents, lateral pushes, and the step on 99 standard rides and all 100 stress rides. After riding with one foot, it failed to maintain contact with both pedals for three consecutive seconds on nine standard rides and four stress rides. Both remaining failures occurred in the standard set. Neither set had simulation errors or numerical divergence.

| Failure replay | What happened | Requirement |
|---|---|---|
| [#2 Returning to both pedals](media/summit/recovery.mp4) | Longest continuous contact was 2.663 s | At least 3 s |
| [#52 One-foot pedaling](media/summit/solo.mp4) | Foot raised for over 3 s, but net work peaked at 15.98 J in a qualifying interval | At least 42 J |
| [#33 Speed section](media/summit/speed.mp4) | A wheel lost load, interrupting the timer. Longest streak was 4.31 s | At least 6 m/s along the level route for 5 consecutive seconds while meeting contact and other conditions |

On the [earlier 233 m course](CITY.md), G1 completed 95/100 standard rides and 94/100 extended rides. We keep those results separate because the course, controller, and scoring criteria differed. The first two mountain trail rounds now count as development data. See [all experiments](docs/trail-results.md).

## How the controller works

Following Jiayi Weng’s *Beating Neural Nets with Code*, we inspect failed trajectories to find the first physical quantity that deviates, edit the controller directly, compare versions from identical starts, and check again on fresh samples. In turns, the controller adjusts hand positions based on road curvature, bike heading, and lean. At a moving barrier, it uses the opening’s current position, velocity, and oscillation frequency to predict where the gap will be when the bike arrives.

The controller sends torque commands to G1’s 29 joints every 2 ms. Physics advances in 1 ms steps. The hands, feet, and saddle transmit forces through contact, with no fixed attachments, steering motor, or wheel assist. On the same 16 early trail routes, the full controller completed 15 rides. Disabling either active pedaling or steering reduced that to zero. [View the comparison](trail_evidence/controls/summary.json)

**Simulation only.** The bike has a low step-through frame, a fixed gear ratio, and 70 mm wide tires with a flat tread profile. At low speeds, the tires provide substantial passive restoring torque. The controller receives noise-free geometry for the road and obstacles within sight. An obstacle entering the bounding volume of the bike or rider ends the ride in failure. The simulation does not model post-impact motion. Camera perception, round-profile tires, loose terrain, and real-world riding remain untested.

## Where to start in the code

| Topic | Files |
|---|---|
| G1 and bicycle physics | [Base model](hl/scene.py) · [Trail scene](trail/world.py) · [Model changes](docs/method.md) |
| Hand and foot coordination | [Basic movements and feedback](hl/policy.h) · [Trail controller](trail/policy.h) · [Policy parameters](trail/experiment.py) |
| Scenario generation | [Turns, obstacles, initial states, and disturbances](trail/course.py) · [Signal placement](trail/signals.py) |
| Scoring every millisecond | [Physics loop](trail/sim.cpp) · [Thresholds](trail/rules.py) · [Evaluator](trail/judge.py) |
| Auditing the results | [Frozen configuration](trail_evidence/frozen3.json) · [All batches](trail_evidence) · [Verification](trail/verify.py) |
| Recreating the video | [Shot list](trail/cinema.py) · [Subtitles and encoding](trail/reel.py) · [Synchronized player](trail/player.py) |

## Reproduce locally

Run these commands from the repository root. We tested on Linux x86-64 with Python 3.12.16, MuJoCo 4.2.0, NumPy 2.6.0, and G++ 15.2.0. Install Git and a C++17-compatible g++ compiler. The first run compiles the native code locally. Simulation and verification run headlessly by default, and the repository includes the models. Skip the first two lines if the environment is already set up.

```sh
uv venv --python 3.12
uv pip install -r requirements.txt
PY=.venv/bin/python
export OPENBLAS_NUM_THREADS=1
$PY -m unittest discover -s tests -v
$PY -m trail.checks
$PY -m trail.verify --replay-failures --jobs 4
```

Verification reconstructs 814 initial states, checks that seeds, routes, and obstacle patterns are isolated across splits, recomputes each group’s statistics, and reruns the physics for all 15 round-three failures. The final line `Standard ride criterion FAIL 0.89` means the standard set fell short of the target. Source, dependency, or trajectory mismatches cause the verifier to exit with an error. Full Git clones also support historical source checks. Use `--no-history` for shallow clones. Extracted archives skip only the historical Git object check by default. Floating-point and compiler differences can affect exact replay.

The commands below replay one success and one failure using zero-based ride numbers, then compare two controllers on the same fresh training routes. Use a new output directory for each batch. By default, the runner draws a master seed from system entropy and records it. Pass `--seed` to specify one.

```sh
PY=.venv/bin/python
$PY -m trail.experiment replay trail_evidence/test3 11 runs/trail/demo3.npz
$PY -m trail.experiment replay trail_evidence/test3 2 runs/trail/recovery.npz
$PY -m trail.experiment run runs/example --split train3 --count 8 --policies phased transfer --jobs 4
```

Each batch stores versions, dependencies, the master seed, and policy parameters in `manifest.json`, initial states and routes in `scenarios.jsonl`, and individual results and aggregate statistics in `results.jsonl` and `summary.json`. Run `.venv/bin/python -m trail.tables` to rebuild the [results tables](docs/trail-results.md) from these records.
