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
