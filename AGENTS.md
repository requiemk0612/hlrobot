# hlrobot

## Goal

Use Heuristic Learning (HL), as described in Jiayi Weng’s *Beating Neural Nets with Code*, to teach a Unitree robot to ride a bicycle in MuJoCo. Start with the G1 by default. Demonstrate that the same controller can maintain balance, pedal to drive the wheels, and travel in the intended direction across plausible initial conditions it has never seen.

Explain the physics, experimental evidence, and limitations clearly in Chinese. For questions about versions, models, or APIs, check the local installation and source code first. Consult current official documentation when needed. Distinguish verified results from hypotheses and plans.

## Required result — surpass Thinking Faster on a harder task

**Design an original cycling challenge that exceeds *Thinking Faster* in task difficulty, physical constraints, and evaluation rigor.** Its 40 m, three-gate slalom with a rolling start is background for explaining the difference. Do not reproduce its course, reuse its 28 rides, or adopt its scoring protocol. Document what makes each new requirement harder and how the evaluator verifies it.

One frozen HL controller must complete all of the following in a single continuous episode, without resets, scripted transitions, or external assistance. These are minimum acceptance targets.

1. **Mount and launch.** Start at rest with the G1 standing beside the bicycle, holding it upright through physical contact. Mount, engage the pedals, and accelerate under pedal power. No permanent hand, foot, or pelvis attachments, powered steering, or motor assistance. Respect joint, torque, and speed limits throughout.
2. **Sustain speed.** On a level timed section, maintain at least 6 m/s (21.6 km/h) along the course for 5 consecutive seconds. Measure ground speed from chassis motion. Wheel spin, brief peaks, and downhill acceleration earn no credit.
3. **Navigate a varied course.** Ride at least 100 m through at least six ordered gates, linked turns in both directions, an uphill and downhill section, and a narrow passage. Randomize the layout, curvature, grades, and gate spacing. Score progress along the route and reject shortcuts, missed gates, and boundary violations.
4. **Avoid obstacles under disturbance.** Include both stationary and moving obstacles, plus randomized changes in grip or lateral pushes. Require collision-free passage. Validate clearances, visibility, and available reaction time before sampling scored rides.
5. **Perform a technical trick.** Require a controlled maneuver such as a wheelie on level ground. For a wheelie, keep the front tire at least 0.10 m clear for 1 continuous second while advancing on the rear wheel, then return to stable two-wheel riding for at least 3 seconds. Verify clearance, contact, posture, and recovery from the trajectory. A bump or uncontrolled bounce cannot qualify.
6. **Stop and dismount.** Brake to a controlled stop inside a marked zone, dismount, and stand beside the upright bicycle with both feet grounded for at least 3 seconds. Distinguish permitted ground contact during mounting and dismounting from a fall or a foot used for support during riding.

Before tuning, specify numerical tolerances, time limits, disturbance ranges, and pass criteria for each phase. Verify physical feasibility with independent checks. Easier drills are for development only. Never remove a hard phase to raise the score.

**Acceptance requires at least 90% complete rides across at least 100 fresh independent test episodes.** Hold out entire route layouts and obstacle patterns as well as seeds. Every counted success must pass every phase. Report full-ride and per-phase outcomes, results by difficulty, and failure replays. If the target is missed, return to development and retain the failed evaluation. Explain the added capabilities and constraints. Scores on different tasks cannot establish a head-to-head win rate.

## References and scope

- Before designing the policy or evaluation, read the Heuristic Learning, MuJoCo, and Robotics sections and the relevant appendices in this repository’s `blog-beating-neural-nets/index.html`. Then study the original code in `~/projects/beating-neural-nets/` in detail. The blog summary alone is insufficient.
  - Read `unitree/365b.py` alongside `unitree/eval.py`. Trace how the initial observation determines the action sequence, how each control interval maps to physics substeps, and how the evaluator uses contacts and trajectories to determine success. This example covers pen spinning with a dexterous hand. Model and validate cycling independently.
  - Study the periodic joint targets, PD feedback, and parameter search in `env/lbg_halfcheetah.py`. Then inspect how `env/mujoco_eval.py` pairs runs by seed and checks individual episode records. The former is an early baseline. The latter evaluates HL policies from EnvPool.
- Use `~/projects/thinking-faster/` only for MuJoCo setup and to document how the new challenge exceeds the published task. Consult `code/README.md`, `code/pyproject.toml`, necessary model loading configuration, and the published task description. Design the physics, course, controller, and evaluator independently. Do not borrow their solutions, prompts, tuned parameters, training procedures, or test cases.
- `~/projects/revo3-heuristic-learning/` demonstrates a different dexterous manipulation task. Read `README.md` and `minimal.py` to see how experiments can reveal simple periodic motions. Prioritize readable, interpretable code over minimizing byte count.
- Treat all reference repositories as read-only. Record which files and revisions informed the work and what you learned from them. This project must run without those sibling directories.

## Environment and physics

Prefer the repository’s `.venv/bin/python` and `requirements.txt`. To rebuild the environment, run `uv venv --python 3.12` followed by `uv pip install -r requirements.txt`. Run this headless smoke test from the repository root.

```sh
.venv/bin/python - <<'PY'
import mujoco as mj
m = mj.MjModel.from_xml_path("demo.xml")
d = mj.MjData(m)
mj.mj_step(m, d)
assert d.time > 0
print(mj.__version__, d.time)
PY
```

`demo.xml` is a falling-ball example. The G1 model is available from MuJoCo Menagerie. The setup reference uses commit `cda5236`. Record the actual asset source, commit, license, model changes, simulation timestep, and control frequency. Batch evaluation should run headlessly.

- First verify joint axes, actuator limits, wheel–ground contact, steering, and power transmission from the pedals. Run comparisons with control disabled and with pedaling stopped to identify the source of kinetic energy and rule out apparent progress from coasting or numerical artifacts.
- Define which observations the policy can read and which actuators it can command. Reset both the simulator and the controller’s internal state every episode. During scored rides, never overwrite poses or velocities, apply hidden thrust, lock roll, or use training wheels to maintain balance.
- Debug in stages if useful. For example, test balance with an initial velocity before adding pedaling. Disclose initial speed, fixed connections, and other simplifications. Report assisted results separately and distinguish rolling starts from standing starts.

## Policy development

1. Build a reproducible evaluator and a minimal baseline first. Define the starting conditions, duration, required progress along the route, allowable heading or lateral error, sustained pedaling requirements, fall criteria, and termination rules in advance. Store numerical thresholds in version-controlled configuration. Never lower them after seeing results.
2. Replay representative training failures. Inspect roll angle and rate, steering angle, crank phase, foot–pedal contact, wheel speed, and actuator saturation. Identify the first physical quantity to deviate and propose a testable explanation.
3. Edit the policy code directly. For example, test whether generating joint targets from crank phase or adjusting steering in response to roll reduces falls. Use the training set to search over a small number of physically meaningful parameters. Do not replace HL with end-to-end deep reinforcement learning.
4. Compare versions on identical initial conditions, then repeat with fresh samples. Record the hypothesis, code changes, sample size, results, and counterexamples. Keep a reproducible baseline and use ablations to determine which changes help.

## Preventing overfitting to a few seeds

- **Split before tuning.** Use independent random streams and disjoint scenario lists for training, validation, and testing. By default, generate a master seed from system entropy and log it. Support replay with an explicit seed. Derive separate streams for scenario generation, disturbances, and parameter search. Check for duplicate seeds and actual initial states across splits. The policy must never read seeds, split names, episode indices, or future disturbances, or look up actions by scenario.
- **Randomize meaningful initial conditions.** Within physically feasible bounds, vary the rider and bicycle’s starting position together, lateral offset and heading relative to the route, initial roll, crank phase, and initial speed where the task allows it. Translating the rider, bicycle, and target together on flat ground does little to test balance. Preserve rider–bicycle contacts. Log sampling ranges, realized initial states, and reasons for rejecting samples. Reject samples only under predefined physical validity rules. Count difficult cases and falls.
- **Training** is for inspecting trajectories, tuning parameters, and editing code. Keep drawing fresh random samples. Fixed failure cases are useful regression tests but cannot establish improvement on their own.
- **Validation** is for comparing candidates and selecting a policy. Pair evaluations on identical scenarios. If you repeatedly adapt the policy to specific validation cases, move those cases into training and replace them with fresh validation samples.
- **Testing** is reserved for final acceptance. Freeze the code, parameters, sampling distribution, sample size, and success criteria before generating and saving the test scenarios with fresh independent seeds. Run the entire set once. Never select the best batch, skip failures, or choose a version based on test results. If test feedback informs any change, reclassify that set as development data, retain its results, and use unseen samples for the next acceptance run.
- Run at least 100 independent episodes for the final in-distribution test. Separately evaluate generalization to larger initial deviations, different friction, or external disturbances. Label small-sample results as exploratory. A single video or a few successful seeds cannot establish completion.

## Deliverables and verification

Provide working commands for environment setup, batch evaluation, and single-episode replay. Save the code revision, dependency and model versions, configuration, seeds, and per-episode results. For each split, report at least the successes and total episodes, success rate with a 95% confidence interval, distance along the route, sustained riding time, and breakdown of failure causes. Stop crediting progress at the first fall. Count numerical divergence and simulation errors as failures and report them separately.

After changes, run relevant tests covering same-seed replay, split isolation, episode resets, action limits, fall detection, and trials without propulsion. State which checks ran and what remains unverified.
