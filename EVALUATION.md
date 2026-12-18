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
