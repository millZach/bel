# Bel’s lab notebook

**Project started December 2026 · First volume recorded December 17, Pacific time**

Can a digital robot learn to walk, recover and sprint without someone animating each step? Bel started as the character in *First Light*. The film gave us a body and a way to show the results. Its choreographed movements were never demonstrations for the learner. The distinction matters most for the backflip. The one in the original film is an authored shot. In this project a learned backflip has to leave the ground, rotate and land under its own motor commands.

This is the ongoing record of what Bel can do, the failures that prompted each experiment and the tests behind each claim. [Evaluation rules](EVALUATION.md) define the scores. The [first 17 runs](results/first-17.csv) preserve the original milestone even as later training continues.

## What actually drives him

Bel is a 12-link rigid body with a free pelvis, under 9.81 m/s² gravity. Nominal mass is 93.2 kg. Each leg has three hip axes, one knee and two ankle axes. Each arm has two shoulder axes and one elbow. Another three axes articulate the spine. This gives 21 motor axes. The head, hands and fingers move with their mounts. They have no separate learned motors in this experiment.

1. Read 128 values. They include orientation, angular rates, center-of-mass velocity, local joint angles and rates, previous servo requests, foot location and ground contact. The walking task adds a desired pace and a two-component cadence clock.
2. Run the same network twice, on the measurement and its left/right reflection. Undo the reflection on the second output and average the two. This gives the controller left/right symmetry without doubling its learned parameters. Physics can still introduce real asymmetry.
3. Convert the 21 outputs into requested relative angles, clip them to each joint’s limits and approach them with a first-order filter. Walking uses a gain of 0.40. Sprinting uses a different action scale and 0.48. Joint servos have finite strength. There is no actuator on the pelvis.
4. Hold those requests for four 1/120-second solver steps. Contacts and gravity determine the next state. Repeat 30 times a second.

The ordinary network has two tanh layers of 96 and 80 units and a linear 21-output layer. Its 21,845 float32 parameters take 87,380 bytes. A separate 20,225-parameter value network supports training. We discard it for playback. The example files include the inference parameters, mirror maps, servo limits and five real input/output pairs per skill.

The learner uses proximal policy optimization. It explores by perturbing its outputs, evaluates rewards and compares the outcome with its value estimate. A fall during training can end that episode. The next episode starts from an explicitly initialized state. An evaluation trial has one initial placement. Restarting a world cannot count as getting up.

The clock supplies timing. We hand-designed rewards for balance, goal speed, contact, alternate foot clearance and later arm drive. We also designed the observation and servo interfaces. What the network discovers is which joint requests keep this particular body moving. Each skill can have its own weights, sensors or switching rule. Bel does not yet have one policy for every task.

## Volume 1 · Learning to move

### 01 · First steps

The original walking run used 192 worlds, 36 decisions per update and 720 updates. That yields 4,976,640 decisions across 33,984 completed episodes. The development score selected update 600. A motionless controller and an untrained network provide the starting comparisons. The walker began with frequent loss of support and eventually discovered alternating steps.

The basic walking test runs seven seconds and asks for 0.54–0.72 m/s. It varies initial orientation, velocity, phase, mass, friction and strength. A clean pass requires upright support at the end, enough progress, at least eight alternating steps, no non-boot floor contact and less than 75 cm of lateral error at the end.

### 02–05 · Falling and standing up

A direct setpoint strategy failed. Switching to incremental motor commands helped Bel push against the ground, but many attempts stalled there. The third recovery strategy rewarded getting the feet under the center of mass and transferring support. It produced a rolling recovery from a forward fall.

The first filmed recovery in run 04 is **world 001, attempt 95**, starting at frame 7,874. At 30 fps that is **04:22 plus 14 frames**. It spans updates 165–166. The first body contact is three frames into that attempt. The start of support that lasts at least 12 frames is frame 61 in the attempt. The whole 93-frame attempt can be replayed from the original motor log.

The fitted collision model adds head and chest hulls. A separate development trial knocked the walker down, waited for contact to settle, used the recovery controller and handed control back to the walker within the same world. Some recoveries inverted the torso. A later attempt to keep the robot low did not yield a dependable alternative. Backward falls remain a separate problem. Getting a striking example and repeatedly passing the randomized tests are different milestones.

### 06–08 · Would fly wiring help?

The comparison used a fixed part of the FlyWire FAFB v783 connectivity map. There are 128 input-side cells, 256 middle cells and 128 output-side cells in the 512-cell version. We modeled simplified spiking and trained the interfaces into and out of this circuit. The model approximates excitation and inhibition. The firing patterns shown in the project come from simulation. No neural activity was recorded from a living fly for these tests.

The interface has 19,221 trainable parameters. One control shuffles relay partners within sign groups before training. A wider variant expands the middle layer to 768 cells. Both endpoints stay at 128. The four runs share the same training budget. Development validation selects a checkpoint independently for each one.

A horizontal shove is applied at two seconds. Each cell below counts successes out of 96 matched starts, with headings distributed around the full circle. The [trial table](results/balance.csv) includes the failures.

| Controller | No push | 18 N·s | 32 N·s | 65 N·s |
| --- | ---: | ---: | ---: | ---: |
| Dense walking network | 96 | 96 | 94 | 16 |
| 512 cells | 96 | 96 | 79 | 3 |
| Shuffled before training | 95 | 95 | 84 | 5 |
| 1,024 cells | 96 | 96 | 84 | 4 |

Removing the cadence signal, removing sensory feedback or rewiring the trained 512-cell circuit in place gave zero passes in separate groups of 96 unpushed trials. The shuffled control learned from scratch. These answer different questions. An already trained network depends on particular routes. This experiment found no clear advantage for preserving the measured topology during training.

The 512-cell policy also walked continuously for five minutes on all 48 endurance starts. It averaged 198.91 m and 517 alternating steps. None finished within the tighter 75 cm corridor. The average absolute drift was 1.92 m. It also changed speed very little with large changes in the requested pace. We kept the dense network for development. These are individual training runs, so the comparison does not establish a general ranking of architectures.

Connectivity and metadata credit goes to the [FlyWire Consortium](https://zenodo.org/records/10676866) and [FlyWire annotations contributors](https://github.com/flyconnectome/flywire_annotations). See [provenance and digests](fly/sources.json) and [research notes](FRUIT-FLY.md). Only the separate data preparation path needs these inputs.

### 09 · Following a command

A new controller started from the walking weights. It receives the requested heading through the sensor coordinate frame. Turning the reference frame applies no force to the body. It learned to make a U-turn, change pace, stop, hold and restart. Each of four command profiles passed 48/48 starts after training. The original walker failed every U-turn and combined turn/stop profile. [Paired trials](results/steering.csv) use seed 456219.

### 10–12 · First run, jump and flip searches

Both boots have to leave the ground repeatedly for the speed test to count as running. The first reliable pace was 2.22 m/s. A standing jump and a backward rotation needed a different learning strategy. We added a 140-weight network to the original stance controller. Twelve elapsed-time features and eight feedback features drive seven combinations of joint actions. A covariance search explores candidate weights by making whole attempts. There are no motion clips, prescribed root paths or launch impulses.

The first jump search found lots of height and a hard landing. Only 16 of 48 perturbed trials passed the first strict test. The first flip search exposed a flaw in the reward. Bel could rotate his chest while his legs trailed. We preserved the misses and added an independent measure of the shoulder-to-boot axis, along with tests for foot-first contact, clearance and sustained balance.

### 13–17 · Sprinting and the limp

The training sequence was walk → sprint → tempo → dash → stride → power → relay. The early fast runner bent the elbows only about 25°. A training-only penalty for arm and leg opposition and elbow flexion raised the bend to about 74° in a matched-speed comparison. The controller still generated all 21 setpoints during playback.

The power policy averaged 4.760 m/s over 48 starts. It covered 100 m from standing in a mean 22.86 s across a separate group of 48. A limited heading request uses lateral position and velocity to help it stay in the lane. Without that guidance an earlier fast policy stayed in the lane on only four of 48 starts. No force pushes it toward the centerline.

We could still see a limp. A 120 Hz replay measured right and left step intervals of 256.37 and 284.80 ms in the early review. Ankle reach differed by 6.95 cm. This happened before the visual rig was involved. Increasing the solver’s velocity/position iteration counts from 16/5 to 224/22 on the same actor and starts cut that timing gap to 0.98 ms in the first trial. But the early actor then missed the required flight pattern on all twelve starts.

The next actor learned better heel recovery and arm clearance. A reference take at relay update 480 had 232.08 and 232.92 ms mean steps and 0.06 cm difference in reach. That take and the earlier one use different paces. We kept the stricter solve and ran a fresh group of 48 trials, seed 719394. Starting 5.1 seconds after release, we measured the next ten seconds.

| Check | Measured across 48 trials |
| --- | ---: |
| Successful sprint in a 1.22 m lane | 48/48 |
| Mean speed | 4.794 m/s, 10.72 mph |
| Mean absolute gap between the two step durations | 3.13 ms |
| Worst gap between mean step durations | 7.08 ms |
| Mean stance duration gap | 0.67 ms |
| Mean difference in reach at contact | 0.29 cm |
| Mean difference in lowest pelvis height | 0.19 cm |

[Individual sprint trials](results/sprint.csv) retain the separate left and right step means. The solver samples every 8.33 ms. Differences smaller than a sample interval describe averages over many strides. This is a visual quality test in simulation.

## What the recordings cover

The first 17 experiments produced 140,496,000 decisions and 1,008,470 completed episodes across all worlds. We archived six simultaneous worlds per run. This is six of 192 worlds for the main trials and six of 96 for the aerial searches. The footage covers 34,765 full or partial attempts. The six-camera clock runs for 779,980 frames, or **7 h 13 min 19 s plus 10 frames**. Counting all views independently gives 43 h 19 min 56 s.

The first two runs predate the camera. Their deterministic reproductions matched the original validation and all 49 saved checkpoints, excluding timing and throughput from log comparisons. Every later run was recorded during training. Both copies of the first volume matched all 921 chunk hashes. The compact public record is the count table. The underlying trajectory chunks, private character, audio and movies stay outside this repository.

A filmed reset marks a new training attempt. A separately replayed evaluation is labeled as a retest. Rendering uses the saved transforms. Slow motion uses the original 120 Hz physics samples. Decorative hoses and fitted armor remain visual elements. We check panel attachment, hand clearance and the floor separately from the physical success tests.

## Current experiments · December 17

The first attempt to link a walk, sprint, slowdown, stop and restart exposed a new failure. On the way down the demand was back at 0.64 m/s while the body was still moving at about 2 m/s. All three initial high-accuracy development trials tipped over. The next training task includes braking. A pass needs an actual release of both feet at speed, a stable stop and new steps after the stop, with no reset.

We are testing falls from both directions, uneven surfaces, gentler jump landings and a complete standing backflip. Keep the physical criteria fixed before comparing networks. Flight with an original propulsion suit is a later idea. It has no results yet.

## How to extend this log

For each new run record its goal, parent checkpoint, seed, world count, solver settings, attempted changes and observed failure. Give the number of trials and the number that passed. Separate development results from the next independent test. Save one ordinary trial, a miss when available and the weight digest. Record which footage came from training, which was replayed, and whether it used a different collision model.
