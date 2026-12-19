# What counts as success

Keep all runs, including failed get-up strategies. Separate time spent training from simulated time. Use 30 decisions per simulated second, 120 physics steps per second, and one initial placement per test. All decision tests have identical bodies for each paired comparison. The two small case studies use different contact geometry where specified below.

## Direct joint control

Compare a conventional walking policy, a FlyWire-based policy and a version with outgoing relay partners reassigned among cells of the same predicted sign. Hold the same 192 worlds, initial random seed, task difficulty, exploration schedule, forward speed commands, training duration and PPO settings. The two spike controllers have the same number of weights. The conventional controller uses its own dense hidden layers. A clock provides a cadence cue. Training rewards alternating foot lift and timing, forward speed, balance and arm coordination. No network sees an animated reference or plays a step sequence.

Use each run's best validation checkpoint. The primary comparison runs to 720 updates of 192 × 36 decisions, or 4,976,640 actions. Track longer experiments separately. Checkpoints are selected on the development set, never on the final 96 trials. One run per design characterizes these particular policies and cannot establish that an architecture is generally superior.

The test in `tests/heldout.py` uses seed 773981 and 96 matched seven-second starts at 0.54–0.72 m/s. Vary the mass, motor strength, friction, initial orientation and velocity. Apply one horizontal torso impulse at two seconds with magnitude 0, 18, 32 or 65 N·s. Sample headings evenly around a full circle. Include a muted-output intervention.

A successful walk ends upright for half a second, stays within 75 cm laterally at the end, has no non-boot floor contacts, covers more than 62% of commanded distance and includes at least eight alternating steps. Each counted step needs three swing frames, at least 1.8 cm of clearance and 8.5 cm of forward advance. Flat-stance drift is the horizontal displacement between the first and last flat samples of the same plant, when both toe and heel are near the ground. The report uses the median of per-trial medians for trials with a measurable plant.

Three additional tests on the unpushed trials intervene on the selected controller with its training over. Rewire the relay outputs in place, remove the two cadence inputs or remove all inputs except speed and cadence. We report these separately. Rewiring a trained controller asks whether it relies on the routes it learned. Training from scratch with the wiring shuffled asks whether those particular routes confer an advantage.

## Recovery test

Train and report this separately. A single placement begins each eleven-second trial. A shove at two seconds points forward or backward within 16°, with strength ranging from 85.54 to 96.46 N·s. Use 96 trials for each direction with seed 839527. Score actual pelvis or torso contact, a return to stable support, a transition to the walking controller and a further 75 cm with at least two alternating strides and no second body impact. The final half-second must be upright. Record the brief settling rule and exact switching thresholds. A training reset can never earn recovery credit.

`stride` is the original capsule and box body. `outer` substitutes hulls taken from the helmet and chest plating. Each run records which one it uses. These are tests in a simulated body with assumed inertial, motor and contact parameters. They give no hardware guarantee.

## Four-point release and sprint

Static placement has zero linear and angular velocity. Both supported forearm ends and both boots must be on the ground throughout the last 28 solver samples of the 0.7 s wait. The measured hip pivot must be above both shoulders. Ankle stagger must exceed 35 cm, with less than 2 mm of center-of-mass drift. Start the clock at release. No external impulse or other placement is allowed.

The final hand contact must end within 28 ticks of release, without another body contact. The lead boot must support Bel at least three ticks longer than the rear boot, then release within 47 ticks. Count a landing only after at least five ticks of swing, more than 12 mm clearance and four sustained contact samples. The back foot must land first, within 75 ticks, followed by the other foot. Mean torso pitch between 150 and 400 ms must be 25–86° forward, with more than 1.15 m of progress in one second.

The running checks resume 0.8 s after release and measure pace from 3 s. Require alternating ground strikes, unsupported flight, no later non-boot contact, a median contact speed under 0.2 m/s, motor torques within 0.02 N·m of their caps, and an active final 1.5 s. The pelvis must stay within 61 cm of the centerline. The short test runs 13 s. In the 100 m test, interpolate the crossing between consecutive center-of-mass samples. Record every failure even when the finish time is absent.

Use 48 starts per group, alternating the lead leg. The first short and distance seeds are 126553 and 405811. The next short and distance seeds are 136839 and 341187. Keep all four cohorts separate. The earlier version uses the outer geometry with a 4.5 mm prediction distance. The landing build uses the same geometry with 46 mm contact prediction. Joint solver iterations are 224/22 throughout evaluation. The heading correction gain is 0.33. A gain of zero disables that feedback.

## Memory under changing grip

Use the same original walking controller as the initialization for each policy. Train 680 updates of 192 worlds and 36 decisions with seed 48817. Compare a recurrent head, a head trained with zero carry, and continued training of the plain actor. Test the original walking policy as well. Clear the trained recurrent actor's state before each decision in a separate intervention. Use the same starts, start properties and external inputs. The primary test has 96 starts, seed 684291, and eight seconds per trial.

At 30 decisions per second, patch onsets are drawn at decision offsets 43–68 and 136–161. Duration is 28–58 decisions. Target boot/floor coefficients are 0.18–0.32, 0.055–0.125 or 0.014–0.050. A fourth condition adds a 14 N·s horizontal shove on the second medium-low patch. Keep the dry run as a control. Require identical observations and commands until the first change can have a physical effect. Verify every motor command against the controller, then replay it through an independent 120 Hz solve with the stored material history. A pass requires the walking distance and step criteria, at least nine alternating steps, no non-boot contact at any solver sample and stable final support for half a second.

## Direction memory

The separate direction exercise trains a binary cue readout. It never changes navigation weights. Repeat each of 24 starts from seed 559621 with opposite cues and with the cell cleared immediately after the cue. Score a signed yaw greater than 0.76 radians in the last 0.4 s, more than 1.24 m of displacement toward the requested side after release, no non-boot contact and hip height above 0.8 m over the final half-second. Check all 120 Hz replays and require both pre-release motion streams to match. Erasing the cell must remove the difference between the two direction trials.

## Standing jump and backflip landings

Keep the original 120 Hz certification and the stricter landing score side by side. Each attempt has one placement, normal gravity, finite motor torques and no impulse. The main flight is the longest contact-free interval after initial boot support. Repeat all motor requests and require bitwise matching poses. The baseline requires at least 300 ms airborne, boot contact first, no contact by other parts, under 21 mm of joint separation, torque excess below 0.02 N·m and at least half a second of quiet upright support at the end.

A jump must rise more than 20 cm at the center of mass, clear 16 cm under both boots and have bilateral takeoff and landing. A flip must invert the chest, turn more than 267° in flight, land beyond 312° and finish between 341° and 379° relative to the start. The angle combines 40% pelvis rotation with 60% chest rotation.

For a **single flight**, require both boots within 75 ms of lift and landing, less than 50 ms of missing early support, initial support before 50 ms, less than 25 mm of pre-jump clearance and no second flight lasting 50 ms or longer. A flip also needs more than 255° of rotation of the line from the boots to the shoulders.

A **planted landing** must additionally satisfy all three checks below. These are project criteria for this simulated body.

- At the first supported sample of each boot within 75 ms of landing, the sole normal must be within 45° of vertical. Require a contact flag and at least one sole edge no more than 8 mm above the floor.
- From 100 ms up to 400 ms after landing, require both boots simultaneously in support, within 16° of level, with both heel and toe no higher than 55 mm for at least 60% of that interval.
- Throughout the rest of the trial, exclude any uninterrupted loss of boot support lasting at least 50 ms.

The 30 Hz version guides training and retrospective screening only. A passing camera sample needs a separate 120 Hz test. Keep the nominal trial separate from randomized starts. Record every miss in `landings.csv`. A value of 180° is the failure value when either boot never arrives in the 75 ms window.

### Landing the backflip

The landing runs keep the walking actor and the seven channels of run 19. They train on the landing build at 224/22, so practice and test use the same contact solver. Three optional parts of the skill stay off unless a checkpoint names them, and their weights start at zero, so a grown checkpoint first reproduces its parent.

- **Landing units** are radial units over the time since touchdown. The launch units stop there. A touchdown is the first floor contact after four or more decisions in a row with nothing on the floor, once the boots have carried the body.
- **Turn units** are radial units over the backward turn of the trunk since the boots left the floor, 40% pelvis and 60% chest, added up between decisions. They are active only in the air.
- **Catch gains** are a second set of weights on the same eight feedback signals. They are active only while the landing units are.

Training may judge each candidate on one unvaried and several varied starts, and may draw the varied starts wider than the tested spread. The test spread stays fixed: friction 0.93 ± 0.096, weight ± 3.5%, motor strength ± 4.5%, pitch ± 0.021 rad, roll ± 0.018 rad, yaw ± 0.037 rad and a starting velocity within ± 0.035 and ± 0.036 m/s.

Use seed 6211 with 32 starts and seed 6212 with 96 starts during development. The 17 validation starts inside a training run use three quarters of the spread and miss the falls at its edges, so pick a checkpoint on development starts. Choose between finished checkpoints with seed 6213 and 192 starts. Freeze the checkpoint before the final test.

The final test uses seed 583417 with 48 varied starts and one unvaried start. Count planted landings among the 48 and report the unvaried start separately. Call the landing repeatable at 46 of 48. Run the earlier stages on the same starts as controls: run 19, then the frozen checkpoint of each landing run.

## Faster running with the same motors

Use the standing runner at update 1400 of velocity01 as a parent for two equal training budgets. The 96 × 80 and 160 × 128 hidden layers both start with the parent's mapping, within floating point precision. Use seed 61739, 192 worlds, 36 decisions per update and 1,000 updates per actor. Keep the 20,225-weight critic and the action limits fixed. The landing build runs 32/7 solver iterations for training. Evaluate at 224/22. Select the checkpoint from the separate 18-run validation group. Changes to cadence and target velocity are control inputs. Keep actual speed separate from the request.

Start each short test upright with a 0.61 m/s request. At 0.38 s begin increasing the request at 1.42 m/s². Steering uses a lateral feedback gain of 0.18, limited to 0.138 radians. Measure the change in center-of-mass position from 6.6 to 16.6 s. Retain every start, including failures. Require alternating strikes, at least 2.25 counted steps per second rounded down, at least 1.25 flights per second rounded down, each lasting 50 ms or more with both boots over 5 mm clear, and more than 9.5% airborne samples. The final 1.5 s must contain a strike and flight. Require zero non-boot contacts, no fall, median support speed under 0.2 m/s and no torque violation over 0.02 N·m. A lane pass adds a maximum deviation of 0.61 m. Use 46 of 48 lane passes as the repeatability threshold. The separate 100 m test includes acceleration.

Use fresh seeds 694721 and 409273 for the short and distance groups. Compare the parent and both actors under a common 6.45 m/s request. Use development sweeps on other starting conditions to select any additional speed requests. Separate speed among passes from speed over the whole group. One trained actor per width gives a case study.

## Transferring sprint speed to a track start

Use the same learned low drive from update 760 of start01, initial contact problem, 21-decision settling time and physical release criteria as the four-point retest. The previous single actor remains the control. For the two-actor condition, give both the same observed body, commands, heading feedback and clock. Blend raw actions by one smooth scalar from 0 to 1 for the entire body, before filtering and clipping the requested angles. The faster actor takes over once. The two-actor trials retain the track start's clock function, even at higher requests. No force, body repositioning or joint target sequence is available.

Choose speed request, handoff timing and gain on development starts only. Compare on 48 paired starts at seed 318723 over 13 seconds from release. Use a separate 48 at seed 783269 with a 23-second window for the 100 m line. Time the race from release. Measure sustained speed after three seconds. Require the same clean low start, running gait and lane checks, with a target of at least 46 combined passes out of 48. Compare the two leg timings, ankle reach and pelvis heights again. Report both the chosen requests and actual speeds.

## Continuous transitions

Give two policies the same observations. Blend the 21 filtered requests with a scalar that depends only on the target speed. The actor for low speeds is the learned steering and stop policy. A second actor takes over at running pace. After 2.4 s of walking, accelerate, run for 3 s, decelerate to a walk, stop for 2.65 s and walk again. Test 48 starts with seed 927431 after development.

Require at least 0.40 m/s in both walking intervals, more than 3.85 m/s while running and over 9.5% genuine flight during that interval. During the central stop window require under 15 cm of displacement, mean absolute forward speed below 0.14 m/s and both boots in support for over 75% of the samples. At least two more steps must follow. The robot stays within 61 cm of the lane center, stays upright, and avoids all non-boot contacts. Recompute both networks, the blend and every solver tick. No repositioning is allowed.

The frozen test uses the landing build with 224/22 iterations. Train the braking runner on the same build at 32/7. Choose the checkpoint, braking request and blend range on development starts from seed 3861. The selected settings are update 1120 of brake01, a 0.90 m/s² braking request and a blend between 0.73 and 1.10 m/s of requested speed. Run the parent runner on the same 48 starts as the control. A 1.12 m/s² braking request is a harder secondary condition. Count 46 of 48 passes as repeatable. Development trials from December 17 used the earlier contact settings.

## Hard stops

Use the transition route, its 48 starts at seed 927431 and its pass rule unchanged. Only the braking request, the hand-off and the networks differ. The request falls at 6 m/s² in the main condition and 8 m/s² in the harder one.

The hand-off by body speed blends the walking and running requests by a gate speed in place of the requested speed. At each decision the gate is the larger of the request and the smaller of the previous gate and the measured speed. The measured speed is the forward speed of the centre of mass, smoothed with a gain of 0.2 per decision. Only a rising request can raise the gate, and the gate never falls below the request. The walking network therefore takes over once the body has slowed.

A braking network is a third actor with the same sensors. The sprint network holds the running side of the blend until the request first falls. The braking network holds it from that decision until the request next rises. Train it on bodies that the frozen sprint network brought up to speed, so its training cannot change the sprint.

Report how the body slowed alongside the pass count. Measure from the first falling request until the quarter-second average speed of the centre of mass is at 1 m/s. Give the time, the distance, the entry speed and the mean deceleration for trials that stayed up. These are reported only and are no part of the pass rule.

Choose the braking checkpoint, the main rate and the hand-off on development starts from seed 3861. The selected settings are update 120 of braker02 behind `brake01/best` and `nav01/best`, the hand-off by body speed and 6 m/s². Run four controls on the same starts: the gentle 0.90 m/s² request, the sprint network alone at 6 m/s² with each hand-off, and the braking network at 8 m/s². The braking network must leave the walk and sprint measurements of every start unchanged. Recompute all three networks, the measured speed, the blend and the choice of network at each decision, then replay every trial. Count 46 of 48 passes as repeatable.

## Obstacle course, flat run

Stage 1 of the obstacle course joins the four-point start, the sprint, a stop and the finish in one unbroken trial on a flat lane 1.22 m wide. Measure distance from where the centre of mass is at the release. One plan turns the measured state into a speed request and a heading request at every decision. It changes stage by distance covered or measured speed, one trial at a time. No stage change moves, steadies or resets the body.

The start network runs from the blocks. At the brake point the request falls to walking pace and a braking network takes the body. Train that network behind the frozen start network, so its training cannot change the start or the sprint. The walking network takes over by measured body speed as in the transition tests, walks for 0.6 s, stops and holds for three seconds. Bel then walks on, runs with the run 27 network, slows with the run 34 braking network, walks over the line, turns about and stops.

Score four stations from the replayed 120 Hz states.

- **Start.** The four-point rules above over the first 1.5 s: still on four supports, hands off the track within 28 samples, rear leg first, a low drive and over 1.15 m in the first second.
- **Sprint.** A quarter-second average speed of at least 4.4 m/s, centred on a sample before the brake point and within the first 15 m.
- **Stop box.** One full second with the centre of mass within 5 cm of where that second began, a mean speed under 0.10 m/s and both boots down for over 90% of the samples. Through that second the centre of mass and both ends of both soles lie between 15 and 20 m.
- **Finish.** The centre of mass crosses 48 m. After the turn the same still second holds at or beyond 48 m, with the pelvis within 20° of facing back down the lane. A fall anywhere fails the finish.

A clean run passes all four stations. It also keeps the pelvis within 0.61 m of the lane centre from the release to the finish line, touches the ground with nothing but the boots once the hands have left, keeps the pelvis above 0.73 m and the torso up-axis above 0.57 from two seconds on, and stays inside the motor torque limits. The lane rule ends at the line because the turn swings wide. Report its width.

Choose the braking checkpoint, both brake points, how fast each request falls, the hand-off and the hold time on development starts from seeds 7311, 7312 and 7313. The selected settings are update 560 of blockstop03, a brake point at 10 m with the request falling at 3 m/s², the hand-off by body speed, and a second brake point at 36 m with the request falling at 2 m/s². The final test is 48 fresh starts at seed 604187 in batches of 12 with 224/22 iterations. Run two controls on the same starts: the run 34 braking network in place of the new one, and the new one with the request falling at 8 m/s². Rebuild every request, network output, motor command and clock from the recorded states, then replay each trial. Count 46 of 48 as repeatable. Report each station alone, falls by stage, where and when the body stopped and the time to the line. The stop is gentler than in the hard stop test. Say so beside the count.

## Obstacle course, jump and backflip

Stage 3 adds two obstacles after the 48 m line of the flat run. A trench 45 cm long and 30 cm deep begins 50 m ahead of where the pelvis starts. A box 75 cm long and 25 cm high begins at 52 m. Both span the lane. The trial runs on the arena build, which has the terrain tiles and the landing contact together. With no course assigned that build repeats landing-build recordings bit for bit. On the tiles the flat run is a new set of trials, so score its stations again.

Bel does not turn at the line. He walks on, stops with his toes short of the trench, jumps it from a stand with both feet, walks to the box, stops, jumps onto it, walks to its far end, stops with his toes short of the edge, and backflips off. Each of the three skills is the residual skill of the backflip tests on the first walking network. Train each jump behind the frozen walking network, which walks to a mark and stops before the skill has the body. Train the flip inside the plan itself from a stand in front of the box, so the frozen walker, the frozen jump and the walker again deliver the stand it flips from. On the box the walker measures its heights from the surface under its boots. A stand that the walker leaves is not the fresh pose of the earlier flip tests. On 24 such stands the run 40 flip landed 16 to 22, and 24 from the fresh pose.

The flip off the box has three inputs that the flip of the earlier tests lacks. They are live only while both boots are off the ground and read zero at every other time. The first is how fast the trunk turns backwards, the mean of the pelvis and chest rates about the sideways axis. The second is the ballistic time left until the centre of mass is 0.81 m above the ground under the pelvis, from its height and vertical speed. The third is the turn the body will have made by then at its present rate: the measured turn since the boots left, plus the rate times that time. Each is centred and scaled (13 rad/s and 5, 0.22 s and 0.15, 5.9 rad and 0.8), clipped to ±2, and drives the seven motor synergies through 21 weights that start at zero. All three come from the recorded state, like every other input, and the replay rebuilds them. A flip saved without them acts exactly as before. `tools/blind.py` writes a copy of a flip with those 21 weights at zero, for a control.

The walker stops at a mark by measured distance. Its speed request shrinks with the distance left between its leading toes and the mark, down to 0.30 m/s, and goes to zero 3 cm short. The marks lie 13 cm short of the trench, 20 cm short of the box and 7 cm short of its far end. The mark, the hand-over to each skill and the hand-back to the walker depend only on measured poses and on time since the last change. Nothing moves, steadies or resets the body.

Score three more stations from the replayed 120 Hz states.

- **Gap.** One flight carries both boots across. At the last supported sample before it both soles lie wholly before the near edge. At the first supported sample after it both lie wholly beyond the far edge. A still second follows before he walks on.
- **Box.** One flight from the ground ends on the box. At the last supported sample before it both soles lie wholly before the box. At the first supported sample after it every boot that touches rests on the top, with both ends of its sole within 1 cm of that height or above. A still second follows with both soles wholly on the top.
- **Flip.** The standing-flip rules above from the top of the box: the chest inverts, the body turns more than 267° in flight, lands beyond 312° and finishes between 341° and 379°. The flight is the longest one after the flip begins. It leaves from the top of the box, and at the first supported sample after it both soles lie wholly beyond the far end. A still second follows on the ground.

The still second is the one of the stop box: the centre of mass within 5 cm of where the second began, a mean speed under 0.10 m/s and both boots down for over 90% of the samples. A clean run passes the four flat stations with the line in place of the turn, and these three. Only the boots touch the ground after the hands leave the track. No joint separates by 21 mm or more at any time, the bound of the flip tests. The posture rule of the flat run, pelvis above 0.73 m and chest up-axis above 0.57, applies while a flat network or the walker has the body. A skill is held to the rules of its own station instead. The lane rule holds to the end. Development trials may begin from a stand in front of the trench. They score the lane and the three new stations only and never count as course runs.

Choose the checkpoints, the three marks, the wait at a mark and the time each skill has the body on development starts. Jump screens use seeds 88123 to 88125 and 88131 to 88134, flip screens 7411 to 7414, 9911, 9912 and 9921 to 9924, chains from a stand 7411 and whole-course runs from the blocks 7311, 7312 and 7313. The first lessons practised on the narrower start range of the flip tests and lost about one run in five at the jumps, so practise the jumps and the flip on the course's own range of floor grip (0.77 to 1.05), motor strength (0.94 to 1.06) and body weight (0.95 to 1.05). The selected networks are update 150 of trench03, update 140 of box04 and update 15 of dismount14. The final test is 48 fresh starts at seed 815263 in batches of 12 with 224/22 iterations. Run three controls on the same starts: the two jumps and the flip chosen before the wider practice (trench02 update 280, box02 update 80 and dismount11 update 20), the chosen flip with its flight readings off, and the run 40 flip in its place. Rebuild every request, network output, flight reading, motor command and clock from the recorded states, then replay each trial. Count 46 of 48 as repeatable. Report each station alone, falls by stage and which way a failed flip fell. The last two development runs from the blocks were clean in 45 and 39 of 48.

Record which matrix library ran the networks, and compare two counts only when the same one ran both. The counted tests of both course stages used the local library. After the stage 3 test its 48 starts ran again with NumPy's multiply, which rounds the last digit differently: 46 clean against 41, with none of the seven failures repeated. The flat run gave 45 against 46. Report the count that was fixed beforehand and state the other beside it.

## Uneven surfaces

The six courses share 48 initial states at seed 720983, a 0.63 m/s request and 16 simulated seconds per attempt. They include a flat surface, a 6° incline and descent, 22 uneven slabs varying by up to 32 mm above and below level, five raised bars 62 mm high, five 63 mm steps up and down, and a mixed course. The offset and selected lengths vary. Use the same actual collision geometry and initial states across controllers. The probe version reads ideal heights under the pelvis, under both boots and at six distances ahead. It has no view of the remaining route.

A pass requires moving past the last obstacle by over 30 cm, covering more than 22 cm in the final second, lateral error under 85 cm and at least 18 alternating steps. Require the pelvis above 78 cm relative to the surface, pelvis and torso up-axis projections above 0.70 and 0.66, and no non-boot contact throughout. Report both the 30 Hz result and the stricter check over all 120 Hz samples. The independent replay must match all poses, motor targets and torque limits. A flat pass alone says nothing about traversing the other courses.
