# Bel

**A simulated humanoid learning to move by trial and error.**

Bel started as a character in a short film. His new motion comes from a controller that reads the body 30 times a second and sends requests to 21 joint servos. Jolt solves the resulting motion at 120 Hz. Lose balance and he falls. The network has to learn what to do next.

[Lab notebook](BEL.md) · [Scoring rules](EVALUATION.md) · [Trial data](results) · [Run the simulator](docs/simulation.md)

## Try one decision

Use Python 3.10 or newer. This example runs offline with the standard library.

```sh
python tools/predict.py walk
python tools/predict.py sprint --sample 3
python -m unittest discover -s tests -p test_public.py -v
```

The examples contain two trained policies and five recorded sensor samples each. Pick a sample from 0 to 4. The script computes the next requested angle for each joint, displays degrees and radians, and checks the answer against the saved setpoints. At sprint sample 3, the largest error between this calculation and the float32 training code is below one millionth of a radian.

This evaluates one control decision. The [full simulation](docs/simulation.md) also needs NumPy, the native physics library and a Linux build.

## What has worked

| Test | Result | Evidence |
| --- | --- | --- |
| Walk after an unexpected 32 N·s shove | 94 of 96 starts | [All 1,536 paired shove trials](results/balance.csv) |
| U-turn, changing speed, stopping and restarting | 48 of 48 per profile | [Before and after](results/steering.csv) |
| First fitted-body sprint | 48 of 48 in lane, mean 10.72 mph | [Step timing and speed](results/sprint.csv) |
| Four-point track start with revised contact prediction | 48 of 48 fresh 100 m finishes in lane, mean 17.83 s | [Starts and finishes](results/starts.csv) |
| Same-width upright sprint after additional training | 46 of 48 short tests in lane, mean 15.42 mph among passes | [Speed and network size](results/capacity.csv) |
| Four-point start with a transfer to the faster runner | 48 of 48 in lane over 100 m, mean 15.71 s. Three falls in a separate set of 48 short trials. | [Paired starts](results/transfer.csv) |
| Walk, sprint, slow down, stop and walk again in one trial | 48 of 48 fresh starts after braking practice. 0 of 48 with the earlier runner. | [Paired transitions](results/transition.csv) |
| Stop hard from a sprint in the same trial | 47 of 48 with a separate braking network, all 48 upright. Sprint to 1 m/s in 1.36 s over 3.75 m, against 4.79 s and 13.20 m. | [Paired stops](results/stopping.csv) |
| Standing backflip landed flat on both boots | 48 of 48 fresh starts planted after six landing runs. 0 of 48 with the earlier flip. The landing peaks at 16 body weights on average. | [Paired flips](results/backflip.csv) |
| Four-point start, sprint, stop in a box, run on, turn and stop in one trial | 46 of 48 fresh starts clean. 0 of 48 with the earlier braking network. He takes 8.2 m to stand still, and a harder stop runs 36 of 48. | [Course runs](results/course.csv) |
| The same course with a 45 cm trench, a 25 cm box and a backflip off it | 41 of 48 fresh starts clean, short of the 46 we call repeatable. 42 of 43 flips landed, and 15 with the flip's flight readings off. Four fell back into the trench after clearing it. The same starts ran 46 clean with NumPy's matrix multiply in place of the local library, so one count of 48 does not settle it. | [Jump and flip runs](results/vault.csv) |
| Remember one direction for 10 s, then turn | 48 of 48 turns, falling to 24 of 48 with the memory cell cleared | [Matched cues at three delays](results/recall.csv) |

The most useful failure so far was a visible limp. Increasing the solver iterations changed the timing even with frozen weights. Additional training improved heel recovery and arm drive. The revised sprint has a mean absolute gap of 3.13 ms between left and right step durations. The [notebook](BEL.md) describes the controls, remaining failures and the separate FlyWire experiment.

## What is here

- `src/` contains a free-base physics model, sensors, feedback policies, training and recording code.
- `examples/` contains inference weights, actuator metadata and check cases.
- `tests/` contains controlled trials, physics replay and data checks.
- `fly/` contains a separate comparison using measured fruit fly connectivity. See the [data credits](docs/simulation.md#data-and-assets).
- `render/` and `tools/` include the six-world recording renderer and the production pipeline. The fitted character, production scene, full training archives and films are private.

The [first 17 experiments](results/first-17.csv) logged 1,008,470 completed episodes. Continuous recordings sampled six worlds from each run. The repository contains the code and compact results. All performance figures refer to this simulation and its assumed motors, masses and contact model.
