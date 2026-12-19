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

## Volume 2 · Starts, speed and contact

### 18–19 · A backflip can fool a score

We kept the walking actor underneath the seven-channel aerial network. Run 18 used 96 worlds, seed 92371, 620 updates, 16/5 solver iterations and a 1.46 s input window. It explored 59,520 attempts. On close inspection, the boots left the ground briefly before the decisive push. This made a reported standing launch questionable. Run 19 started over from the walking actor with 48/9 iterations, a 1.56 s window and seed 71309. The 96 worlds completed 72,960 attempts in 760 updates.

A development retest of update 560 turned roughly 334° in flight and 355° overall. Bel touched down on his toes, bounced and held a precarious stance. Only three of 32 perturbed starts passed the rotation and support checks. None passed the cleaner landing test without a bounce. The trajectory is a useful failure. The original film's hand-authored flip remains separate.

The camera review covered 1,818 training attempts with an inverted chest and an upright finish across runs 18 and 19. In run 18 only four of 967 met the new [sole and support checks](EVALUATION.md#standing-jump-and-backflip-landings). All four used an earlier hop of 29–32 cm. In run 19 the median angle of the steeper boot at touchdown was 84.1°. None of the 851 met the new checks. These are 30 Hz training samples. A clean landing claim requires a fresh 120 Hz replay.

### 20 · How fast is Bel?

An earlier checkpoint of the original sprint series, relay update 1160, held 12.22 mph for ten seconds on all 48 starts. At the more aggressive request, only 39 passed. The 46 clean 100 m finishes at the dependable setting averaged 20.23 s. These starts were upright.

Run 20 started from that checkpoint. The actor still has 21,845 parameters. Seed 83215, 192 worlds, 36 decisions per update, 1,480 updates, 32/7 solver iterations and 40,893 completed attempts. We raised the requests, rewarded velocity and airborne strides, and kept the same body, torque limits and free pelvis. Development validation picked update 1400.

On 48 starts from seed 937591 the frozen actor covered the measured ten seconds at a mean **14.10 mph**. All 48 stayed in lane. We timed from 6.6 s through 16.6 s, measured forward displacement of the center of mass and solved every command again at 120 Hz. A separate 100 m group from seed 64893 yielded 47 clean finishes, a 17.78 s mean and a 17.40 s best. The higher speed exposed a contact issue described below. These values belong to the earlier collision settings.

In the [clock test](results/pace.csv) we changed the same actor from 30 to 60 decisions per second, preserving the command filter's decay per unit time. The faster clock reached 14.38 mph across 47 successful runs. Only 46 stayed in lane. At 30 Hz the forward/backward hip motors were at or above 98% of their limits on about 60% of the measured solver samples. At 60 Hz they were still there 58% of the time. The [per-axis report](results/motors.csv) suggests the hip actuators are worth watching. It cannot identify a hard speed ceiling or prove a larger network would help.

### 21 · From four points to the first stride

The upright policy began at walking pace. We now solve one stationary placement with staggered boots and two distal forearm supports. The hips sit just above the shoulder pivots. No initial velocity, push or launch mechanism. After a 0.7 s hold, the network produces all 21 setpoints. One sensor indicates how recently the start signal occurred. During the first 0.9 s that signal fades to zero. The boots and arms support Bel against gravity throughout the hold. Fingers and wrist mounts are visual. The filmed fingers close as the forearms leave the ground.

Run 21 used velocity update 640 as its parent because it transferred to the new stance more reliably than several later snapshots. Seed 31821, 192 worlds, 36 decisions per update, 1,320 updates, 32/7 iterations. We archived 61,318 completed attempts and selected update 760 by development validation. Testing used 224/22 iterations. A limited heading request depends on lateral position and velocity. It exerts no force.

| Four-point trial group | Clean short runs | In-lane 100 m finishes | Mean clean 100 m |
| --- | ---: | ---: | ---: |
| Earlier solver, original starts | 44/48 | 45/48 | 17.66 s |
| Revised contacts, same starts | 48/48 | 48/48 | 17.73 s |
| Revised contacts, fresh starts | 48/48 | 48/48 | **17.83 s** |

The earlier solver looked ahead only 4.5 mm for approaching contacts. A shoe moving downward at 4 m/s can travel 33 mm in one solver step. One filmed retest showed almost 50 mm of temporary penetration. We tested swept collision and an increased speculative distance. The latter worked better in the development tests. The landing build anticipates up to 46 mm and excludes a speculative contact from the support flag when the body's lower bound is more than 2.5 mm above the plane. Motor replay and scoring use that same build. The selected fresh retest had a maximum visual overlap of 3.2 mm at placement and less than a millimeter during the subsequent run. We kept the earlier results. Different collision settings matter when comparing speeds.

On the fresh short runs Bel averaged 2.14 m in the first second and 13.19 mph in the timed section. The rear foot left after about 32 ms on average, the lead foot after 244 ms. The mean absolute right/left step gap was 2.84 ms. The [288 individual trials](results/starts.csv) include every start and both lead sides. The 100 m race clock starts at the release signal and ends at 100 m of center-of-mass travel.

### 22 · What can Bel remember?

The first walker reads a single sensor packet at a time. Its weights keep the results of training. The packet also contains physical traces of earlier decisions, such as joint rates and the last servo requests. The controller has no separately learned state that carries forward between decisions.

For the memory test, a small gated recurrent layer runs next to that same dense walker. The layer has 16 state values per view of the body and 4,976 extra weights including biases. Both mirrored views share those weights and hold separate state. Each new attempt clears its own state. Training differentiates through sequences of 36 decisions, masking the ends of individual attempts. Tests compare single decisions with batched sequences, check the gradients numerically and verify that old inputs have no influence across a reset.

Run 22 began with the walking checkpoint. Seed 48817, 192 worlds, 680 updates, 36 decisions, 16/5 iterations, 4,700,160 decisions and 23,403 completed episodes. The simulator changes the floor material twice during a test without announcing the change to the learner. Every recording stores the actual material and the motor command. The walking observations never receive the coefficient. A separate replay of a filmed 228-frame training attempt matched throughout.

A 16-trial development test at the lowest grip produced 2 successful walks with the original controller, 15 after recurrent training, and 15 when we cleared the trained memory before every decision. More practice with slippery surfaces may explain the improvement. This small test cannot attribute the gain to recurrence.

### A controlled memory check · Remembering a turn

To isolate memory from balance we trained another instance of the 16-value cell on one bit of information. Its only job is to retain a direction. This was a supervised exercise with 240 batches of 16 prompts, seed 2719, and sequences up to 149 decisions. The frozen steering network from run 09 still chooses all 21 motor requests. The grip-trained policy did not learn this behavior.

For each of 24 starting conditions we gave the cell either a left or right signal for 0.2 s. All later inputs to the cell were zero. Bel walked straight until a common go signal arrived after 0.5, 3 or 10 seconds of silence. The readout set a heading demand that increased gradually. No cue direction was sent to the walking controller during the delay. An independent replay checked every stored pose, and the opposite-cue pairs matched exactly up to the go signal.

| Silent delay | Memory kept | Cleared at the end of the cue | Correct in both directions with memory |
| --- | ---: | ---: | ---: |
| 0.5 s | 48/48 | 24/48 | 24/24 pairs |
| 3 s | 48/48 | 24/48 | 24/24 pairs |
| 10 s | 48/48 | 24/48 | 24/24 pairs |

When erased, both cues led to identical motion. Bel turned left regardless of the earlier instruction. He could retain the one trained direction for longer than the training sequences. This check says nothing about remembering a route, learning new tasks during playback or general intelligence.

### 23–24 · Can practice alone explain the grip result?

We repeated the surface training with two controls. Run 23 used the same additional weights as the memory head and cleared its state before every decision during both training and evaluation. Run 24 continued training the original dense actor with no extra weights. The three runs started with exactly the same six walking weight and bias arrays, training seed 48817, 192 worlds and 680 updates of 36 decisions. Run 23 completed 23,297 episodes and run 24 completed 23,306. The separate validation set selected updates 640, 680 and 560 in runs 22, 23 and 24 respectively.

The [2,400 trial outcomes](results/grip.csv) include every failure. For each surface use the same 96 starts. The dry, mild, slick and slick-plus-shove conditions gave 96 successes for every policy. The two lowest-grip patches were the useful test.

| Controller | Successful walks on the lowest grip | Non-boot contacts | Mean distance over all starts |
| --- | ---: | ---: | ---: |
| Original walker | 15 / 96 | 79 | 2.37 m |
| Original with surface practice | 93 / 96 | 3 | 5.33 m |
| Larger head trained with state cleared | 91 / 96 | 1 | 5.07 m |
| Recurrent, memory kept | 94 / 96 | 2 | 5.50 m |
| Same recurrent weights, memory cleared | 92 / 96 | 3 | 5.48 m |

The original retrained actor and the recurrent one both passed 91 cases, both missed one, and split five cases 2–3. Clearing the recurrent state caused two additional failures. Practice explains most of the improvement in these runs. We have one training seed and too little evidence to choose a larger controller for balance. A pass also requires sufficient progress, a steady finish, steps and limited drift, so some misses have no body contact.

Each attempt started once. We reconstructed the sensor readings, state updates and all 12,096,000 requested motor angles. Replaying the inputs and floor history in fresh worlds reproduced the stored poses over 2,304,000 solver steps. Direction recall remains a distinct test with [288 cue trials](results/recall.csv) and frozen navigation weights.

### 25–26 · Does a larger network sprint faster?

We continued the upright runner from update 1400 of run 20. Run 25 kept the original 96 and 80 hidden units. Run 26 expanded the layers to 160 and 128. That raised the actor from 21,845 to 43,957 parameters. Both started with the parent's weights and behavior. The widest initial difference on 512 test observations was under 0.000001 in raw controller output. The 20,225-parameter critic, 21 motors, 30 Hz control loop and contact model were the same.

Each run used seed 61739, 192 worlds, 1,000 updates of 36 decisions and a 32/7 solve on the landing build. The 6,912,000 decisions per run yielded 28,883 completed episodes in run 25 and 29,068 in run 26. The validation scores picked updates 920 and 840. The [frozen settings and digests](results/capacity.json) cover the independent 224/22 tests. Each row has 48 short trials and 48 different distance trials. Mean speeds and times below include the in-lane passes only.

| Upright runner | Request | Short passes | Sustained mph | 100 m passes | Mean 100 m |
| --- | ---: | ---: | ---: | ---: | ---: |
| Parent | 6.45 m/s | 46/48 | 14.12 | 46/48 | 17.73 s |
| More practice | 6.45 m/s | 42/48 | 15.31 | 42/48 | 16.49 s |
| More practice, wider | 6.45 m/s | 38/48 | 15.24 | 39/48 | 16.65 s |
| More practice | 7.50 m/s | **46/48** | **15.42** | **46/48** | **16.39 s** |
| More practice, wider | 7.50 m/s | 43/48 | 15.47 | 43/48 | 16.50 s |

At the higher request the wider runner completed the gait in 46 short trials, but three left the lane. Keeping the original width gave the better result under the 46-pass rule. Including failures, the two short-test means were 15.17 mph at the original width and 14.91 mph at the larger width. The faster request also changes the cadence input. Neither a larger network nor a larger request promises more speed.

Hip pitch was at or above 98% of its torque cap for 73.1% of sampled hip readings in the original-width 7.50 m/s passes. That suggests a physical constraint worth investigating. We have [480 outcomes](results/capacity.csv) and only one training seed per width. The result does not establish a general limit on network capacity.

### The four-point start meets the faster runner

The low start still uses run 21, update 760, through the first 1.55 seconds. We then blend its raw outputs with run 25 over 1.50 seconds. The same scalar applies to the whole body before servo filtering. Both networks see the same sensors and clock. The stance is a supplied initial condition. The physical release and every subsequent step are under motor control.

| Four-point start | Request | Short passes | Sustained mph | 100 m passes | Mean 100 m |
| --- | ---: | ---: | ---: | ---: | ---: |
| Start controller throughout | 6.45 m/s | 48/48 | 13.21 | 48/48 | 17.77 s |
| Transfer to run 25 | 7.50 m/s | 45/48 | 15.34 | 48/48 | 15.71 s |

The first-second distance and release matched within every pair. The short tests use seed 318723. Three of the faster runs fell and returned a hand to the ground. Their first release and subsequent contacts are recorded separately. This misses the repeatability threshold by one trial. The 100 m tests use a separate seed, 783269. Every transfer finished in lane in 15.34–16.21 seconds. The mean absolute step-time difference in those finishes was 5.17 ms.

We changed both the controller and the final speed request. The [192 trial records](results/transfer.csv) measure the combination. The [four configuration records](results/transfer.json) identify the checkpoints, starts and replay counts. We checked 2,177,280 moving joint requests and 430,848 solver steps including the holds.

### Reading the 30-second progress film

The opening shows the first 40 decisions in world 001 of the verified reconstruction of run 01. The next cut is a separate fall with an untrained network. Exploration noise enters after the raw output in those two shots. The remaining cuts show frozen policies at successive milestones. The shove, fall and return to walking in the middle are one continuous attempt. Several separately trained controllers contribute across the edit.

Each dot belongs to one real input, hidden unit or motor output. Its light depends on signal magnitude and change at 30 Hz. For the first three layers we show the root mean square of the two reflected sensor passes. At the output we undo the reflection and average the two predictions, as the controller does. The curves highlight a subset of the strongest weighted contributions. Position and color distinguish layers. Bel uses continuous activations.

The knee traces are the filtered angle requests in degrees. The small circles show actual boot support. The two displays can disagree when a motor asks for motion that contact or a torque limit prevents. Speed uses center-of-mass travel over the preceding second or the available fraction since release.

There are 863 active frames. The other 37 contain a 15-frame settling interval after impact and 22 samples of the supplied start stance, including the initial placement. For 45 frames of the start both actors are active. Their displays use the same blend coefficient as the control loop. The closing shot skips ahead in the same race. Its 15.94 s time is the first trial of the new distance group, measured from release to 100 m of center-of-mass travel. The group mean was 15.71 s.

The [trace extractor](tools/milestone_trace.py) regenerates sensor views, policy outputs and target angles from the saved runs. The [film checks](tests/milestones_check.py) verify the layers, cut order, contact sounds, time and frame hashes against those private recordings. Presentation code never supplies motion to the physics tests.

### 27 · Learning to slow down

The sprint networks had only practised speeding up. In the first transition trials the request fell back to 0.64 m/s while Bel was still moving at about 2 m/s. The walking network took over a body it could not hold, and every trial fell.

Run 27 continued the 5.18 m/s runner from update 480 of run 17. The actor keeps its 21,845 parameters and its sensor inputs. In each practice attempt Bel walks, speeds up to a random top request of up to 5.4 m/s, holds it briefly and follows the request down at 0.66–1.70 m/s² to a walk of 0.49–0.89 m/s. The reward blends the walking score at low requests with the parent's running score at high ones. It adds a cost for moving faster than requested. Seed 57143, 192 worlds, 36 decisions per update, 1,200 updates and 32/7 solver iterations on the landing build. The run completed 36,889 attempts across 8,294,400 decisions. Development validation picked update 1120. All 18 of its validation runs sprinted, slowed and settled into a walk.

The [transition test](EVALUATION.md#continuous-transitions) is one unbroken trial of 21.5 seconds. Bel walks, speeds up to a 5.18 m/s request, sprints for three seconds, slows down, walks, stops for 2.65 seconds and walks again. The steering network from run 09 handles walking and the stop. The runner takes over as the request rises through 0.73–1.10 m/s and hands back on the way down. One scalar blends the two sets of 21 requests. It depends only on the requested speed. No force, reset or repositioning is available.

We chose the checkpoint and a 0.90 m/s² braking request on development starts. The selected runner passed 24 of 24 there at each of four requests from 0.80 to 1.12 m/s². A separate group of 12 had one fall at 1.12 m/s² and none at 0.90 m/s².

| Runner in the transition test | Braking request | Passed | Stayed up | Sprint speed |
| --- | ---: | ---: | ---: | ---: |
| Parent, run 17 update 480 | 0.90 m/s² | 0/48 | 0/48 | 4.82 m/s |
| Run 27, update 1120 | 0.90 m/s² | **48/48** | 48/48 | 4.41 m/s |
| Run 27, update 1120 | 1.12 m/s² | 47/48 | 47/48 | 4.41 m/s |

All three rows share 48 fresh starts from seed 927431, the landing build and 224/22 iterations. The 1.12 m/s² row is a harder secondary condition, and its trial is a second shorter. In the 48 passes Bel drifted 6.5 cm on average while stopped and 9.5 cm at most. Both boots were down for 98% of the stop. He took three or four steps after it and stayed within 48 cm of the lane centre. The parent kept running near 2 m/s as the request reached walking pace, and fell in every trial. The one miss at the harder rate fell a second after the hand-off back to the walking network.

For each trial we recomputed both networks, the blend and all 21 requests at every decision, then replayed the motion in a fresh world. That covers 1,921,248 requests and 365,952 solver steps. The [144 trial records](results/transition.csv) keep every failure. The [three configuration records](results/transition.json) identify the weights and starts. The six recorded training worlds hold 1,173 attempts. A replay of filmed attempt 187 in world 001 matched across all 337 frames.

Braking practice cost speed. At the same 5.18 m/s request the new runner sprints at 4.41 m/s where its parent held 4.82 m/s, and it takes longer to get there. On 12 separate standing starts both ran cleanly, at 4.39 and 4.81 m/s. The faster runners from runs 20 and 25 have not learned to brake. The stop itself belongs to the walking network. There is one training seed. The earliest development trials used the earlier contact settings. On the landing build the parent also fell in all six development starts.

### 28–34 · Stopping hard

Run 27 takes 4.8 seconds and 13.2 metres to come down from a sprint to 1 m/s. We asked for a faster stop by letting the speed request fall faster. On 12 development starts the same runner passed 12 at 1.5 and 2.0 m/s², 6 at 3.0 and none at 4.0. The body was not the limit. Once it started to slow it lost about 2.4 m/s every second. The falls came at the hand-off. The blend followed the request, so the walking network took over a body still moving at 1.6–2.4 m/s.

The first change is to the hand-off. The blend now follows the larger of the request and a smoothed measurement of the body's own forward speed, which may only move down between requests. The walking network takes over once the body has slowed. With that change alone run 27 passed 12, 11, 9 and 1 of 12 development starts at 0.90, 3.0, 4.0 and 8.0 m/s².

Five training runs then tried to teach one network to sprint and to stop hard. All five started from run 27 with 192 worlds, 1,200 updates of 36 decisions and 32/7 iterations on the landing build. Each used 8,294,400 decisions.

| Run | Change | Seed | Attempts | What happened |
| --- | --- | ---: | ---: | --- |
| 28 | Requests fall at up to 5.5 m/s² | 60427 | 39,199 | Validation top speed fell from 3.5 to 1.6 m/s |
| 29 | Reward follows a reference that falls at 3.5 m/s² at most | 73519 | 37,451 | 8 and 7 of 12 at 4 and 12 m/s² |
| 30 | The same with a 4.5 m/s² reference | 73519 | 37,999 | 11 and 9 of 12 |
| 31 | The fastest request rises while the body keeps up | 84067 | 36,725 | Reached 4.59 m/s². Top speed fell to about 2.6 m/s |
| 32 | The same with another seed | 84068 | 36,493 | Reached the 5.0 m/s² cap. Top speed fell to about 1.2 m/s |

The counts for runs 29 and 30 are development starts with the new hand-off and the checkpoint that validation picked. Every one of the five gave up sprint speed. A fall ends an attempt and forfeits the reward after it, and a body that arrives slower is easier to stop. Runs 29 and 30 sprinted at 3.95–4.23 m/s in development where run 27 holds 4.40 m/s, and they stopped no sooner than run 27 with the new hand-off. Runs 31 and 32 kept up with ever harder requests by no longer sprinting. We did not take them to the transition test.

Runs 33 and 34 remove that option with a third network. Run 27 sprints, frozen, until the request first falls. A braking network then has the body until the request next rises. It has the same 21,845 parameters and sensors and began as a copy of run 27. It never controls the sprint, so it cannot arrive slower. In its practice attempts three of four requests fall at 1–12 m/s², and half of the attempts reach the top of the speed range. Run 33 used seed 91573 and completed 28,972 attempts. Validation picked update 720. Run 34 continued from it with seed 91574 and less exploration noise, and completed 28,559 attempts. Validation picked update 120.

On 24 development starts run 34 passed 24 at both 6 and 8 m/s². Run 33 had passed 24 and 23 there, 20 at 12 m/s² and 22 at the gentle 0.90 m/s². With the hand-off by request it passed 4 of 12 at 6 m/s². The braking network and the new hand-off are both needed.

We froze run 34 update 120, the hand-off by body speed and a 6 m/s² request before the final test, with 8 m/s² as a harder secondary condition. The [hard-stop test](EVALUATION.md#hard-stops) reuses the 48 starts of the transition test. No hard-stop development touched them.

| Stopping from the sprint | Request | Hand-off | Passed | Stayed up | Time to 1 m/s | Distance |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| Run 27 alone, gentle | 0.90 m/s² | request | 48/48 | 48/48 | 4.79 s | 13.20 m |
| Run 27 alone | 6.0 m/s² | request | 0/48 | 0/48 | | |
| Run 27 alone | 6.0 m/s² | body speed | 19/48 | 24/48 | 1.90 s | 5.42 m |
| With the braking network | 6.0 m/s² | body speed | **47/48** | **48/48** | **1.36 s** | **3.75 m** |
| With the braking network | 8.0 m/s² | body speed | 45/48 | 45/48 | 1.30 s | 3.61 m |

Time and distance run from the first falling request until the body's quarter-second average speed is at 1 m/s. They cover the trials that stayed up. With the braking network the 48 times ranged from 1.13 to 1.70 s and the longest distance was 4.36 m. Bel entered the stop at 4.40 m/s and lost 2.52 m/s every second on average. The sprint is unchanged at 4.41 m/s with 45% of it airborne, because the same frozen network runs it in every row. In the main row he drifted 6.1 cm on average while stopped, kept both boots down for 98% of the stop and took three or four steps after it.

The one miss stayed on its feet and drifted 28.7 cm during the stop, past the 15 cm limit. At 8 m/s² three trials fell. For each trial we recomputed all three networks, the blend, the measured speed and the choice of network at every decision, then replayed the motion in a fresh world. That covers 2,728,656 requests and 519,744 solver steps. The [240 trial records](results/stopping.csv) keep every failure. The [five configuration records](results/stopping.json) identify the weights and starts. The six recorded worlds of the seven runs hold 7,761 training attempts. One late attempt from each run was replayed from its archived commands, and all seven matched.

The request falls at 6 m/s² and the body slows at about 2.5. The stop is quicker because the walking network waits for the body, and because the braking network holds the body up while it slows. The hand-off reads the forward speed of the centre of mass from the simulator. A real machine would have to estimate it. Gentle requests are better left to run 27 alone. Requests above about 8 m/s² fail on the route. The request starts toward zero 1.3 seconds after it reaches walking pace, before the body has slowed. The sprint is still run 27's 4.41 m/s, and the faster runners from runs 20 and 25 have not been paired with a braking network. Each run has one training seed, apart from the pair 31 and 32.

### 35–40 · Landing the standing backflip

Run 19 turned over and came down on its toes. On the landing build at the test's 224/22 solver settings it landed none of 32 development starts. A frame trace showed two faults. Bel arrived with his soles near vertical and folded into a squat. The launch clock was still running, and at 1.33 s it fired a second backward jump that put him on his chest.

Six runs worked on the landing. All keep the walking actor underneath and the seven channels of run 19. All train on the landing build at 224/22, so practice and test use the same contact solver, with 91 decisions per attempt. Three [optional parts of the skill](EVALUATION.md#landing-the-backflip) were added along the way. Each starts with zero weights, so the grown network first repeats its parent.

| Run | Starts from | Change | Seed | Attempts | Weights |
| --- | --- | --- | ---: | ---: | ---: |
| 35 | Run 19 | Reward for level soles and a soft touchdown | 40127 | 38,400 | 140 |
| 36 | Run 19 | Five landing units whose clock starts at touchdown | 40129 | 48,000 | 175 |
| 37 | Run 35 | Landing units and a reward for staying on the boots | 40131 | 57,600 | 175 |
| 38 | Run 37 | Each candidate judged on one unvaried and three varied starts | 40133 | 76,800 | 175 |
| 39 | Run 37 | Eight turn units that respond to how far the trunk has turned in the air | 40137 | 76,800 | 231 |
| 40 | Run 39 | Catch gains, and seven varied starts per candidate drawn 25% wider than the test | 40139 | 115,200 | 287 |

Together the six runs made 412,800 attempts and 37,564,800 decisions.

The reward of run 35 was not enough. The soles arrived level, at a median of 5° on development starts, but the launch kept playing through the landing. Bel came down still turning at about 11 rad/s and went over backwards. Run 36 let the touchdown end the launch. The launch units stop at the first floor contact after the flight and five landing units begin. That gave the first planted landings, 12 of 32 development starts.

Run 37 added three measures to the reward: the share of the remaining time spent on the boots alone with the chest up, the trunk's turning rate just before touchdown, and whether the weight is heading over the boots just after it. At update 240 it had 29 certified and 22 planted landings of 32. More training made it worse, 15 certified at update 600.

On 96 development starts run 37 fell nine times, and the falls split by power to weight. Strong or light bodies turned 331–339° in the air and went over backwards. Weak or heavy ones turned 303–316° and fell forwards. The flip was timed by the clock alone. Run 38 scored every candidate on several starts and removed most rebounds, but kept those falls. Run 39 added units that respond to the measured turn, so the body can open earlier or later, and reached 89 certified of 96. The falls left at an earlier checkpoint, update 140, were weak and heavy starts. They came down at 2.95 m/s against 2.52, with the hips 25 cm ahead of the ankles against 13 cm. Run 40 gave the landing its own feedback weights and practised on starts drawn wider than the test.

Checkpoints were chosen on development starts. The 17 validation starts inside a run use three quarters of the tested spread and miss the falls at its edges. The update that validation picked in run 39 landed 73 of 96 development starts, while update 240 landed 89. In run 40 neighbouring checkpoints differed by up to 14 of 96. Its four best went to 192 more starts. Update 180 had the most planted landings, 284 of 288, with the other three at 280 to 283. We froze it before the final test.

The [final test](EVALUATION.md#landing-the-backflip) uses 48 varied starts that no development run had seen. Every stage flips from the same 48.

| Standing backflip, 48 starts | Certified | Single flight | Planted landing | Another body part on the floor |
| --- | ---: | ---: | ---: | ---: |
| Run 19, before | 1 | 0 | 0 | 47 |
| Run 35, landing reward | 0 | 0 | 0 | 48 |
| Run 36, landing units | 25 | 20 | 19 | 23 |
| Run 37, reward for staying on the boots | 43 | 38 | 38 | 5 |
| Run 38, several starts per candidate | 45 | 43 | 42 | 3 |
| Run 39, turn units | 44 | 44 | 44 | 4 |
| Run 40, catch gains and wider practice | **48** | **48** | **48** | **0** |

Run 40 also planted the unvaried start. Across the 48 Bel left the floor at 0.30 s and landed at 0.76 s. He was in the air for 0.47 s, between 0.45 and 0.49. His centre of mass rose 0.29 m. He turned 329° in the air, between 319° and 338°, and finished at 351°, between 348° and 354°. The soles met the floor 4° from level on average and 14° at most. He sank 0.16 m, came down 0.31 m ahead of where he started and stood quietly for the last 2.5 s of the 4 s trial.

For each of the 343 trials we recomputed every decision from the frozen weights and replayed the motor requests in a fresh world. That covers 41,503 decisions and 166,012 solver steps, and every pose matched bit for bit. The [343 trial records](results/backflip.csv) keep every fall. The [seven configuration records](results/backflip.json) identify the weights. The six recorded worlds of the six runs hold 15,600 training attempts. A 30 Hz screen for an inverted chest, no other body part on the floor and an upright finish passes 24, 593, 1,932, 2,164, 2,076 and 1,604 of them, run by run. The last recorded attempt of each run was replayed from its archived commands, and all six matched.

The landing is hard. The peak contact force averaged 16.0 body weights and reached 22.9 in one trial. Run 35 landed at about 11 and fell. The reward for a soft touchdown lost to the reward for staying up, and softer landings are still open. Forty-eight of 48 does not mean he never falls. The frozen network fell four times in 288 development starts. Run 40 changed three things at once, so the table cannot say how much the catch gains, the wider practice or the larger number of starts each contributed. Each run has one training seed, and later checkpoints of the same run can be much worse. Touchdown is read from the simulator's contact flags and the turn from its trunk orientation. A real machine would have to estimate both. The test covers a standing start on a flat floor within the stated spread of friction, weight, strength and starting pose. It does not cover pushes, slopes or walking away afterwards. The flip is low, a 0.29 m rise with a tight tuck. The film's hand-authored flip remains separate. When this test was written none of these trials had been rendered on the fitted body.

### The landed backflip on the fitted body

The unvaried start of the run 40 flip is now a ten-second film on the armoured body. `tools/flip_plan.py` takes the replayed 120 Hz trial and writes two shots with a fixed camera each: the first 3.2 s in real time, then 0.15 to 1.40 s at quarter speed from the side. All 248 frames are recorded physics samples and none is interpolated. The renderer reported no detached panel and no arm passing through the body in any frame. The film is one trial with no disturbance. The gloves keep one fixed wrist angle so the fingers clear the knees in the tuck. At touchdown the fitted soles dip up to 2.3 cm below the floor for three samples. The film is silent.

### 41–46 · Braking out of the blocks and the first course run

Stage 1 of the [obstacle course](EVALUATION.md#obstacle-course-flat-run) opens with the four-point start, a sprint and a stop inside a box. No network could make that stop. The start network of run 21 leaves the blocks and reaches about 5.8 m/s, where run 27 sprints at 4.4. On 18 block starts with a falling request the run 34 braking network kept none upright, run 27 kept two and the start network kept none. Handing the sprint to run 27 passed 0 to 2 of 12 development starts over four timings.

Runs 41 to 46 train a braking network for that arrival. `src/blockstop.py` repeats the method of runs 33 and 34 one stage earlier. The frozen start network runs each practice attempt from the blocks until the request first falls. From then the learner has the body, and only its decisions are scored. It cannot change the start and it cannot arrive slower. The request falls 2.2 to 5.0 s after the release, in a quarter of the attempts at 0.66–1.7 m/s² and otherwise at 1–12 m/s², to a walking request of 0.49–0.89 m/s. All six runs use 192 worlds, updates of 36 decisions and 32/7 iterations on the landing build.

| Run | Starts from | Change | Seed | Attempts |
| --- | --- | --- | ---: | ---: |
| 41 | Run 34 | A braking network behind the frozen start network | 91581 | 40,219 |
| 42 | Run 21, the start network | The same lesson from the start network's weights | 91582 | 41,928 |
| 43 | Run 41 update 1320 | Less noise, and the request falls 2.4 to 3.5 s after the release | 91583 | 30,288 |
| 44 | Run 41 update 960 | The same from an earlier checkpoint | 91584 | 30,627 |
| 45 | Run 41 update 1320 | A cost for leaving the lane centre | 91585 | 28,486 |
| 46 | Run 41 update 1320 | Twice that cost | 91586 | 28,402 |

Runs 41 and 42 made 1,600 updates and 11,059,200 decisions each. The other four made 1,200 updates and 8,294,400 decisions each. Together the six made 199,950 attempts and 55,296,000 decisions. Validation in run 41 picked update 1320 with 17 of its 18 block starts upright. Run 42 collapsed in the middle of training and came back to 16 of 18, so the later runs continue from run 41.

`src/circuit.py` is the course plan. At each decision it turns the measured distance and speed of each trial into a stage, a speed request and a heading request, and it picks the networks for that stage. Three things were chosen on development starts from seeds 7311, 7312 and 7313 with the whole plan running.

**How fast the request falls.** With run 41 update 1320 on 48 starts the clean runs were 24 at 8 m/s², 38 at 6, 40 at 4 and 47 at 3. Seventeen fell at 8 and none at 3. Run 34 did better under hard requests than gentle ones. This network arrives 1.3 m/s faster and is the other way round.

**Which checkpoint.** The sideways drift during the stop depends on which foot is down when the request falls, and that depends on where the brake point lies. Eleven checkpoints ran from brake points at 9.4, 10.0, 10.4 and 10.8 m with 48 starts each. Run 43 update 560 was clean in 186 of 192, with 47, 48, 46 and 45. Run 41 update 1320 had 176 and only 36 of 48 at 10.0 m. Three checkpoints of run 45 had 179 to 182 and three of run 46 had 142 to 167, so a cost for leaving the lane centre did not help. Run 44 had 166 and 171.

**The second slow-down.** After the box Bel walks on, runs with run 27 and slows before the line with the run 34 braking network. With the request falling at 6 m/s², the rate of the hard-stop test, that pair fell in 6 of 96 course starts. At 2 m/s² from 36 m it fell in none of 96, and in none from 35.5 or 36.5 m.

A tighter turn at the far end fell. With a walking request of 0.40 m/s in the turn 6 of 7 finished, and none at 0.30. The plan keeps the tested 0.64 m/s turn over 6.4 s. With every setting frozen the plan ran clean in 22 of 24, 48 of 48 and 95 of 96 development starts. Nobody fell and three left the lane.

The final test is 48 fresh starts at seed 604187 with two controls on the same starts.

| Flat course run, 48 starts | Start | Sprint | Stop box | Finish | In lane | Fell | Clean |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Run 43 braking network, request falls at 3 m/s² | 48 | 48 | 48 | 47 | 46 | 1 | **46** |
| Run 34 braking network in its place | 48 | 48 | 0 | 0 | 38 | 48 | 0 |
| Run 43 braking network, request falls at 8 m/s² | 48 | 48 | 44 | 43 | 38 | 5 | 36 |

In the main row Bel peaked at 5.76 m/s, between 5.62 and 5.92, and the request fell at 10.15 m. He was down to 1 m/s 2.21 s later, a slowing of 2.14 m/s². The still second began 6.72 s after the release with his centre of mass at 18.36 m, between 18.06 and 18.82, and his soles between 17.87 and 19.01 m. That is 8.21 m past the brake point. He crossed the 48 m line at 28.74 s and stood still facing back down the lane at 38.13 s. The turn carried his pelvis 2.29 m from the lane centre, between 2.19 and 2.42. The largest joint gap was 1.48 mm and no motor request passed its torque limit.

Trial 0 fell at the second slow-down, 20.2 s in and 43 m down the lane. Trial 30 stayed up and passed every station, but its pelvis was 0.63 m from the lane centre while it stopped, 2 cm over the edge. With the run 34 network all 48 fell between 3.0 and 3.8 s, 2 to 5.5 m past the brake point. Under the 8 m/s² request Bel slowed at 2.75 m/s² and stopped at 16.17 m, 6.02 m past the brake point, but four fell as they came to rest and one on the walk out of the box.

For every trial we rebuilt each request, each network output, the blend, the motor commands and the clock from the recorded states with a fresh plan, then replayed the commands in a fresh world. That covers 126,828 decisions, 2,663,388 motor commands and 519,408 solver steps, and every one matched. The saved first trial is identical in all three runs up to the decision that starts the brake. The [144 trial records](results/course.csv) keep every fall and miss. The [three configuration records](results/course.json) identify the weights, the plan and the starts. The six recorded worlds of the six runs hold 6,285 training attempts. A late complete attempt from each run was replayed from its archived commands, and all six matched.

The stop is gentle. The request starts to fall 5 m before the box and Bel takes 8.2 m to stand still. He loses 2.14 m/s every second, against 2.52 in the hard-stop test from a slower sprint. The harder request stops 2.2 m sooner and leaves 36 of 48 runs clean. The settings were picked where the sideways drift is small, and a different brake point can put another foot down at the wrong moment. The 20 to 48 m stretch has no obstacle yet. The turn swings 2.3 m wide after the line, so the lane rule ends at the line. Trials run in batches of 12, and the same start in a different batch follows a slightly different path, so a count belongs to its batches. The plan reads distance and speed from the simulator. A real machine would have to estimate both. The lane is judged on the pelvis centre and the boots can be nearer the edge. Each run has one training seed. Run 43's chosen checkpoint is an early one, and later checkpoints of the same run were worse. The course film is a stick figure drawn from the recorded states. The run has not been rendered on the fitted body.

### 47–56 · A trench, a box and a backflip off it

Stage 3 of the [obstacle course](EVALUATION.md#obstacle-course-jump-and-backflip) puts two obstacles after the 48 m line of the flat run. A trench 45 cm long and 30 cm deep begins at 50 m, and a box 75 cm long and 25 cm high at 52 m. Bel no longer turns at the line. He walks on, stops in front of the trench, jumps it from a stand, walks to the box, jumps onto it, walks to its far end and backflips off. From the blocks to the still second after the flip it is one trial of about 50 seconds with no reset.

The stage runs on a new build with the terrain tiles of the uneven-surface tests and the landing contact of the backflip tests together. Each of the three skills is the kind of skill run 40 is: a small set of weights that adds seven motor channels to the first walking network, found by search. The jumps have 231 weights and the flip 308.

A skill has to start from the stand the walker leaves. The run 40 flip lands 24 of 24 from its own fresh pose and 16 to 22 of 24 from a stand the walking network has just made. So every lesson begins with the frozen walker. It walks to a mark and stops, and only then does the learner have the body. The walker stops its leading toes within −3.5 to +9.9 cm of a mark when its speed request shrinks with the distance left. The marks lie 13 cm short of the trench, 20 cm short of the box and 7 cm short of its far end. Bel stands 1.2 s at each before the skill begins.

| Run | Skill | Starts from | Change | Seed | Attempts |
| --- | --- | --- | --- | ---: | ---: |
| 47 | Box | A blank skill | A jump onto a box that grows to 25 cm during the run | 52013 | 76,800 |
| 48 | Trench | A blank skill | A jump over a trench that grows to 45 cm | 52017 | 76,800 |
| 49 | Box | Run 47 update 380 | Full height, eight starts per candidate drawn 25% wider | 52027 | 38,400 |
| 50 | Flip | Run 40, through four stopped lessons | Inside the course plan, with the landing aimed 17 cm ahead of the boots | 52041 | 57,600 |
| 51 | Trench | Run 48 update 280 | Practice on the course's range of grip, strength and weight | 52063 | 57,600 |
| 52 | Box | Run 49 update 80 | The same | 52065 | 57,600 |
| 53 | Box | Run 52 update 130 | The same again with smaller steps | 52069 | 43,200 |
| 54 | Flip | Run 50 update 120, through two stopped lessons | The course range, behind the run 52 jump | 52067 | 33,600 |
| 55 | Flip | Run 54 update 60 | Behind the run 53 jump, the landing aimed 21 cm ahead | 52071 | 14,400 |
| 56 | Flip | Run 54 update 60 | Behind the run 53 jump, the landing aimed 17 cm ahead | 52073 | 14,400 |

Together the ten runs made 470,400 attempts and 111,364,800 decisions. Eleven more lessons were stopped by hand once a screen showed what they would give. They have no run number and no chapter in the recording catalog. Six of them are ancestors of the final flip, and each checkpoint that was carried on had been saved before its lesson stopped. The line runs from run 40 through four stopped lessons to run 50, through two more to run 54, and on to run 56. The [simulation guide](docs/simulation.md#obstacle-course-jump-and-backflip) has every command.

**The first trench score threw the boots ahead.** It paid for where the rear heel came down. The search kicked the legs forward and sat down: after 80 updates the centre of mass was 0.76 m behind the heels at touchdown and all 16 screened jumps fell. That lesson was stopped. The score now counts distance only as far as the point over which the body could still come to rest, from where the weight is and how fast it travels at touchdown. Run 48 jumped the full trench after 60 updates.

**The box needs a walk along the top.** The first box jumps landed their heels anywhere from 0 to 46 cm past the near edge, so a flip from where they landed would need a different distance every time. The walker takes the body to the far end and stops with its toes about 5 cm from the edge. On the box it measures the ground from the surface under its boots.

**Where the flip has to land.** The first flips from the box went over backwards. Across 180 screened flips, those that stood were the ones whose weight was heading 9 to 24 cm ahead of the boots just after touchdown. The landing reward of the flat-floor flip is best at 4 cm, which is the tipping point after a 25 cm drop. Run 50 aims at 17 cm.

**One count of 48 cannot rank two flips.** The same flip stood on 23, 34 and 35 of the same 48 starts when the stand before it differed by a few decisions of timing. The 17 validation starts inside a lesson cannot rank checkpoints either. Checkpoints were picked on screens of 184 to 384 starts and the leader was screened again on starts it had not been picked on.

**The flip was launched blind.** On 225 flips a straight-line fit on the start values explained 55% of where the weight ended up heading. A stronger, lighter body turned further and landed on its heels. In flight the same thing can be read much earlier: the trunk's spin, the time left until the ground and the turn the body will have made by then explain 81% of it 0.2 s before touchdown. The flip now has those three [flight readings](EVALUATION.md#obstacle-course-jump-and-backflip) as inputs, live only while both boots are off the ground. A search over the reading weights alone gave no gain in 80 updates. A search over all weights with the readings in place stood 325 of 369 screened flips (88%), against 308 of 370 for its parent without them. With its reading weights set to zero that same flip stood 277.

**Practice was narrower than the course.** The lessons took their varied starts from the flip tests. The course's own starts vary about 1.4 times as widely in floor grip, motor strength and body weight. A whole run from the blocks on 48 development starts was clean in 34, with 5 falls at the trench and 5 at the box. The jumps failed at the edges of the range, by motor strength over body weight.

| Jumps that pass of 192 course starts | Below 0.93 | 0.93 to 1.08 | Above 1.08 | All |
| --- | ---: | ---: | ---: | ---: |
| Trench, run 48 update 280 | 7 of 15 | 163 of 167 | 2 of 10 | 172 |
| Trench, run 51 update 150 | 10 of 15 | 163 of 167 | 10 of 10 | 183 |
| Box, run 49 update 80 | 3 of 15 | 157 of 167 | 9 of 10 | 169 |
| Box, run 53 update 140 | 15 of 15 | 161 of 167 | 10 of 10 | 186 |

A launch that is the same for every body throws a strong light one too far and a weak heavy one short. Runs 51 to 53 practise on the course's range. On 384 starts the trench jump went from 352 to 368 and the box jump from 340 to 376. With the new jumps the whole course ran clean in 39 and 35 of 48 on two development seeds, and the flip was the weak station at 75 of 88.

**A flip belongs to the jump in front of it.** Each new box jump leaves a slightly different stand. The flip that stood 153 of 180 behind the run 49 jump stood 138 of 184 behind the run 52 jump. Run 54 practised behind that jump and reached 160 to 163. Behind the run 53 jump seven more bodies got onto the box and no more flips stood, 158 of 191 against 160 of 184. Runs 55 and 56 practised behind it. Run 56 update 15 stood 183 of 191 on the starts it was picked on and 171 of 192 on fresh ones (89%). After the wider practice where the weight heads at the landing barely follows power to weight any more (correlation −0.14 and −0.28 on two screens). Run 55, with the target at 21 cm, peaked at 173 of 191. With run 56 the whole course ran clean in 45 and 39 of 48 development starts. We froze runs 51, 53 and 56 before the final test.

The final test is 48 fresh starts at seed 815263 with three controls on the same starts.

| Whole course, 48 starts | Stop box | Line | In lane | Gap | Box | Flip | Fell | Clean |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Runs 51, 53 and 56 | 47 | 47 | 46 | 43 | 43 | 42 | 6 | **41** |
| The jumps and flip from the narrower practice | 47 | 47 | 44 | 41 | 40 | 35 | 13 | 34 |
| Run 56 with its flight readings off | 47 | 47 | 46 | 43 | 43 | 15 | 33 | 14 |
| The run 40 flip in its place | 47 | 47 | 45 | 43 | 43 | 0 | 46 | 0 |

All 48 passed the start and the sprint in every row. Forty-one of 48 is short of the 46 we call repeatable.

In the clean runs Bel crossed the 48 m line at 28.8 s. He left the ground for the trench with his toes 17 cm short of it, between 11 and 22, was in the air for 0.35 s and landed his heels 25 cm past the far edge, between 14 and 30. He jumped onto the box in 0.27 s and landed his heels 23 cm past its near edge. He began the flip with his toes 5 cm from the far end, between 1 and 12. He was in the air for 0.50 s, turned 305° before touchdown, between 289° and 318°, and finished at 351°. His centre of mass travelled 0.67 m forward, so this backflip moves the way he faces, and his heels came down 27 cm past the box, between 18 and 35. The still second after the flip began 48.2 s after the release, between 47.5 and 49.6. The largest joint gap was 10.2 mm and no motor request passed its torque limit.

Seven runs were not clean. Four landed 25 to 30 cm past the trench and went down backwards into it 1.2 to 2.0 s later. One fell at the first stop, 4.1 s in. One flip landed and went over backwards a second later. One run passed every station with its pelvis 0.70 m from the lane centre on the flat stretch, 9 cm over the edge. Of the 43 that reached the far end of the box, 42 landed the flip.

The controls say what each change bought. The networks from the narrower practice lost 6 at the trench, one at the box, one on the walk along its top and 4 of 39 flips. With the readings off the same flip turned 298° instead of 305°, 17 of 43 came down short of the end of the box, and 26 fell forwards. The run 40 flip has no reason to travel. It came down on the box or against its end 41 times of 43 and landed none.

For every trial we rebuilt each request, each network output, each flight reading, the motor commands and the clock from the recorded states with a fresh plan, then replayed the commands in a fresh world. That covers 291,000 decisions, 6,111,000 motor commands and 1,180,128 solver steps, and every one matched. The [192 trial records](results/vault.csv) keep every fall and miss. The [four configuration records](results/vault.json) identify the weights, the plan and the starts. The six recorded worlds of the ten runs hold 11,280 training attempts. A late complete attempt from each run was replayed from its archived commands, and all ten matched.

The count is 41, not 46, and it is one draw. Four of 47 fell at the trench here, against 2 of 92 in the development runs with the same jump. The flip landed 42 of 43 here and 85 of 90 there, and 89% on its fresh screen. Its checkpoint was the best of thirteen screened, and an early one: update 15 of 30. Two earlier flip lessons peaked early and then drifted down. Each run has one training seed. The jumps are standing jumps. Bel stops in front of each obstacle and waits 1.2 s, and the plan gives each skill four seconds. The skills had to practise on the spread of bodies they would meet. Trained on a narrower one they failed outside it, and nothing here says how they do beyond the course's range. A flip trained behind one box jump lost a tenth of its landings behind another. The plan reads distance, toe position and the ground under the boots from the simulator, and the flight readings come from its trunk rates and centre of mass. A real machine would have to estimate all of them. The stretch from 20 to 48 m still has no obstacle. The tiles have limits of their own: with 8 m/s of forward speed 3 of 264 dropped bodies passed through a tile, and a fallen body sinks into one. The test fails any trial with a joint 21 mm apart, and none came near it. Trials run in batches of 12, and a count belongs to its batches. The course film is a stick figure drawn from the recorded states. The run has not been rendered on the fitted body.

### 57–58 · After the course test: the trench sit-back, and a flip that feels its body

Everything in this chapter is development. No new test was counted and the course result is still 41 of 48. The plan still uses the networks of that test.

| Run | Skill | Starts from | Change | Seed | Attempts |
| --- | --- | --- | --- | ---: | ---: |
| 57 | Trench | Run 51 update 150 | Practice scores all four seconds the course holds the jump, not the first three | 52075 | 46,080 |
| 58 | Flip | Run 56 update 15 | A body reading from the jump onto the box, with 84 new weights on the launch. Only those are searched | 52077 | 28,800 |

The two runs made 74,880 attempts and 20,954,880 decisions. One more flip lesson was stopped by hand after 17 updates and has no run number.

**Practice scored three seconds of a four-second jump.** The jump trainer scored 91 decisions of the skill, 3.03 s. The course plan gives the jump 120. Three of the four trench falls in the course test came after 3.03 s, where no lesson had ever looked. Run 57 scores all 120. Its update 90 stayed up on 382 of the 384 starts it was picked on, against 368 for the jump of the test, and on 378 of 384 fresh ones against 373.

Whole runs from the blocks show the difference better. These are 192 development starts on four seeds, with the box jump and the flip of the test behind each trench jump.

| Trench jump | Cleared the trench | Fell there | Flips landed | Clean of 192 |
| --- | ---: | ---: | ---: | ---: |
| Run 51 update 150, the jump of the test | 182 of 187 | 6 | 170 of 181 | 169 |
| Run 57 update 40 | 186 of 187 | 1 | 170 of 185 | 169 |
| Run 57 update 90 | 187 of 187 | 0 | 171 of 187 | 170 |

**The flip took back what the trench gave.** The trench falls are gone and the clean count did not move. Of the six starts that used to fall at the trench, three now run clean and three fall at the flip. Seven other starts that were clean now fall at the flip, and six that fell there are clean. Thirteen flips changed their outcome because a jump two stations earlier changed. Many of the flips that land have little to spare.

**The flips are lost at the weak end.** Across the 553 flips of those twelve development runs, bodies with motor strength over weight below 0.95 landed 58 of 82. All the others landed 453 of 471. The 82 are the same starts met three times, about 27 different bodies. A flip that lands turns 306° in the air and touches down at 331°. A weak body on a slippery floor turns 246° to 288°, comes down with its heels at the box and falls forwards. A weak body on a grippy floor turns 299° and goes over backwards. A strong one that falls turns 314° to 322° and goes over backwards too.

**Practising on weak bodies broke the strong ones.** The stopped lesson moved half its practice starts to weak motors under a heavy body. On 191 screened starts the weak end stayed where it was, 21 or 22 of 24. The strongest bodies went from 28 of 32 to 9 of 32 and the count from 183 to 117, with 55 of the 74 falls over backwards. One launch cannot serve both ends of the range. The flight readings act after the launch, and they do not have the reach to make up the difference.

**What Bel can feel before he flips.** The flip needs to know the body before it launches. Motor stiffness scales with strength, so a standing knee should sag in proportion to weight over strength. It does, but the walker keeps balancing on the box and the sag is buried: the knees alone explain 4% of strength over weight, six leg joints together 64%. The jump onto the box says it far more clearly. The fastest upward speed of his centre of mass in that push, 1.26 m/s on average, explains 94% across 191 attempts.

**A reading that did not help yet.** The flip now can take that speed as an input. It multiplies the twelve launch units through 84 weights of its own, which start at zero, so the same flip is unchanged until a lesson moves them. Run 58 searched only those 84. On the starts the test flip was picked on, the checkpoints that had moved stood 173 to 178 of 191 against 183. On a second set it stood 173 to 180 of 192 against 171. Over both sets its best checkpoint stood 357 of 383 against 354, which is no difference. The new weights reached 0.05 on average where the launch weights are near 1. Floor grip decides the weak end as much as strength does, and the jump speed does not carry grip (correlation 0.06).

With the reading in the code, the counted course test was run again on its 48 starts and wrote the same trial records byte for byte. The six recorded worlds of the two runs hold 1,080 training attempts, and a late complete attempt from each was replayed from its archived commands and matched.

**The same 48 starts, counted twice.** The networks multiply their matrices with a local library when the machine has one and with NumPy when it does not. The two round the last digit differently. Over a 50 s run that is enough to send a trial another way: by the 48 m line the two versions of a run were 0.24 s apart on average, and their flips turned 5° apart. Run again with NumPy, the 48 starts of the course test were clean in 46 where the counted run had 41. None of the seven failures came back. Two other starts failed, one at the trench and one at the flip, and 39 starts were clean both times. The flat course of runs 41 to 46 went the other way on its 48 starts, 45 against the 46 it was counted at, with 43 clean both times.

| Same starts, same weights | Local library, as counted | NumPy multiply |
| --- | ---: | ---: |
| Flat course, clean of 48 | 46 | 45 |
| Trench, box and flip, clean of 48 | 41 | 46 |
| Fell at the trench | 4 | 1 |
| Flips landed | 42 of 43 | 46 of 47 |

Each version repeats itself exactly. Clean copies of both course commits ran their counted tests again with the local library and wrote the same trial records byte for byte. The counted result stays 41 of 48, because that run was fixed before it was made and the NumPy run was not. It does mean one count of 48 cannot say whether this course is at 41 or at 46, and that a failure in a run this long belongs to chance as much as to its start. Across every whole run made with these three networks, the two above and the 192 development runs, 256 of 288 were clean, which is 89%.

Read these numbers as development. The 192 whole-run starts were used to compare three trench jumps and the screens to pick checkpoints, so none of them is a result. Run 57 update 90 is the trench jump for the next counted test. One lesson of 60 updates over 84 weights does not show that a body reading cannot help; it shows that this one did not. With the trench mended, about 5 of 192 runs still fall while easing down from the run, near 44 m, and the flip loses about 16 of 187, so 46 clean of 48 needs a flip that lands nearly every time.

### Ideas for later

A climbing experiment would need a wall with measurable holds, actual grip and release controls, load limits, reach sensing and a test for controlled weight transfer. Start with hanging and moving one hand. Test a small traverse before asking for a full route. Bel's current hand meshes have no learned grasp dynamics. A propulsion suit is also on the idea list. Neither project is underway.

## How to extend this log

For each new run record its goal, parent checkpoint, seed, world count, solver settings, attempted changes and observed failure. Give the number of trials and the number that passed. Separate development results from the next independent test. Save one ordinary trial, a miss when available and the weight digest. Record which footage came from training, which was replayed, and whether it used a different collision model.
