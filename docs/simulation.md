# Run Bel locally

Use the [quick start](../README.md) for a portable, single-decision example. The commands below run from the repository root in Bash. All names here are new experiment directories. Use different names if you repeat a command.

## Native physics

The test system uses 64-bit Linux, an x86-64 CPU with AVX2 and FMA, g++ with C++20 and OpenMP, Python 3.14 and NumPy. Jolt Physics 5.6.0 is a separately installed dependency. The native build needs its headers and a position-independent Release static library. Set `JOLT_HOME` to the prefix containing `include/Jolt/Jolt.h` and `lib/libJolt.a`, or use `local/Jolt`. Match the CPU, object stream and precision flags in [build.sh](../build.sh). A mismatched Jolt configuration may fail to link or initialize.

```bash
export PYTHONPATH=src:tests
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
unset FL_TRACK FL_ARMOR FL_LAND FL_CAST FL_GRIP
mkdir -p checks logs runs
bash build.sh
FL_ARMOR=1 bash build.sh
FL_TRACK=1 bash build.sh
python3 -B tests/gradients.py
```

These compile the original body, an alternative with helmet and chest convex hulls, and a third build with terrain. The environment flags select the matching shared library at import time. The optional `local/blas.so` fast path is specific to the original setup. NumPy is the default fallback. Set `FL_NUMPY_ONLY=1` to use NumPy explicitly. A different library, CPU or batch size can change the last digits of reductions. Tiny differences can accumulate over a long closed-loop simulation.

## Use the recorded policies

NumPy can restore the portable parameters to the native inference format. These exports contain the actor only. Training continuations also require the value function and training state. Both exports refuse to replace an existing file.

```bash
python3 -B tools/predict.py walk --save-actor build/walk.npz
python3 -B tools/predict.py sprint --save-actor build/sprint.npz
python3 -B tests/heldout.py local-walk build/walk.npz --force 0 32 --count 6 --threads 1
python3 -B tests/replay.py evaluation/local-walk/push-32-first.npz
FL_ARMOR=1 python3 -B tests/trackmeet.py build/sprint.npz local-sprint \
  --speeds 5.18 --style relay --guide .18 --acc 1.42 --t0 5.1 \
  --iterations 224 --corrections 22 --seed 719394 --seconds 15.1 \
  --threads 1 --batch 2 --n 2
```

These small checks exercise the complete control loop. For the 96-start balance table, omit `--count` and `--force`. To repeat the 48-start sprint choose `--n 48 --batch 12` under a new name and run `python3 -B tests/step_report.py NAME`. A smaller batch is a different cohort. Match the recorded dimensions for comparisons.

## Train a new walker

Start with a short plumbing check. This creates training snapshots and a six-world motion log. It will not train a useful policy in two updates.

```bash
FL_PACK=1 python3 -B src/record.py train local-smoke --n 24 --h 36 \
  --batch 216 --threads 1 --updates 2 --seed 284
python3 -B tools/read_camera.py local-smoke
python3 -B tools/find_attempts.py local-smoke
python3 -B tools/read_camera.py local-smoke --take 0 1 checks/first.npz
python3 -B tests/camera.py checks/first.npz
```

For the full first experiment use `FL_PACK=1 python3 -B src/record.py train walk01 --n 192 --threads 6 --h 36 --updates 720 --seed 284`. The baseline training budget is 4,976,640 control decisions. Recording samples six parallel worlds. Disk use grows with the number of updates.

For a diagram of the training floor, install the Cairo development headers, pkg-config and FFmpeg with libx264. No production scene is needed.

```bash
g++ -O3 -std=c++17 -fPIC -shared render/floor.cpp -o build/libfloor.so $(pkg-config --cflags --libs cairo)
python3 -B render/training.py local-smoke checks/floor.mp4 "First steps" "Six worlds" --threads 1
```

The recording stores transforms immediately after each motor interval and before any reset. The mint line marks a fresh episode. A steady boot highlight represents contact. The training display shows the episode count through the previous completed update. The original session identifiers in `plans/` describe an existing archive and require its underlying files.

## Targeted tests for the new builds

The landing and cast builds share the fitted collision geometry. They compare speculative contacts with a swept boot collision test. The grip build uses the original walking body with a changeable floor. Set only the flag for the requested build.

```bash
FL_LAND=1 bash build.sh
FL_CAST=1 bash build.sh
FL_GRIP=1 bash build.sh
FL_GRIP=1 python3 -B tests/memory_checks.py
```

The arena build has the terrain tiles and the landing contact together, for the obstacle course with jumps. On a course a body part reports support only within 2.5 mm of the ground under it. With no course assigned the build repeats landing-build recordings bit for bit.

```bash
FL_TRACK=1 FL_LAND=1 bash build.sh
export FL_TRACK=1 FL_LAND=1
python3 -B tests/build_check.py
python3 -B tests/build_check.py steps
python3 -B tests/arena_check.py checks/catch01-take.npz checks/spin01-take.npz
python3 -B tests/drop_check.py
unset FL_TRACK FL_LAND
```

`tests/build_check.py` prints a digest of a fixed open-loop motion. Run it with each build's flags before and after a native change: an unchanged build prints the same digest. `tests/arena_check.py` replays the landing-build takes you name and checks the reported support on raised ground, a drop, a trench, an edge and a box face. `tests/drop_check.py` prints a known limit of the tiles. It drops the standing body at 3 to 13 m/s. With 8 m/s of forward speed, 3 of 264 drops pass through a course tile and none through the plain floor. The course test therefore fails any trial in which a joint separates by 21 mm.

For a small training exercise, compare recurrent and zero-carry heads from the same initialization. These commands do not require a private checkpoint. The short training budget exercises file formats and gradient flow. It cannot reproduce the published full-training scores.

```bash
for head in trace instant
do
  FL_GRIP=1 FL_PACK=1 python3 -B src/record.py traction "local-$head" \
    --controller "$head" --n 24 --h 36 --duration 244 --batch 432 \
    --threads 1 --updates 2 --seed 48817 --std .257 --endstd .107
done
FL_GRIP=1 python3 -B tools/read_camera.py local-trace --take 0 1 checks/trace.npz
FL_GRIP=1 python3 -B tests/camera.py checks/trace.npz
FL_GRIP=1 python3 -B tests/traction_test.py local-grip \
  trace=runs/local-trace/best.npz trace-clear=runs/local-trace/best.npz \
  instant=runs/local-instant/best.npz --threads 1 --n 4 --batch 4 --scenes dry slick
```

To repeat the direction exercise, train a navigation actor first or use one you already trained. The stand-alone memory fit records every cue, hidden state and output. The steering test uses that cell and the frozen navigation actor.

```bash
python3 -B src/recall.py checks/recall-learning
python3 -B tests/recall_test.py recall --nav runs/nav01/best.npz
python3 -B tools/recall_view.py
```

The two actor examples in this repository reproduce the first walk and first fitted sprint. Later experiments use their own training checkpoints. The following examples assume those local run directories exist. An experiment must have its original configuration, including the same solver build. Fresh repeats can diverge across machines and libraries.

```bash
FL_ARMOR=1 python3 -B tests/bandwidth.py runs/velocity01/1400.npz clock-repeat
FL_LAND=1 python3 -B tests/starts.py runs/start01/0760.npz blocks-repeat \
  --top 6.45 --gain .33 --seed 136839
FL_LAND=1 python3 -B tests/starts.py runs/start01/0760.npz race-repeat \
  --top 6.45 --gain .33 --seed 341187 --seconds 23 --finish
```

## Additional checks

Use the walking actor exported in [Use the recorded policies](#use-the-recorded-policies). The 3.5 s course exercise checks controller and replay consistency. Most obstacles require a longer test to finish.

```bash
python3 -B tests/test_touchdown.py -v
FL_TRACK=1 python3 -B src/terrain.py
FL_TRACK=1 python3 -B tests/trail.py build/walk.npz local-ground \
  --seconds 3.5 --n 2 --threads 1
FL_TRACK=1 python3 -B tests/trail.py build/walk.npz local-probes \
  --seconds 3.5 --n 2 --threads 1 --probes
```

This small airborne search exercises the two kinds of landing and the 120 Hz reviewer. Two updates suffice for checking the software. The runs are much too short to learn these skills.

```bash
for task in flip jump
do
  FL_ARMOR=1 FL_PACK=1 python3 -B src/record.py cushion "local-$task" \
    --task "$task" --base build/walk.npz --n 12 --h 91 --repeat 2 \
    --seed 391 --updates 2 --threads 1
  FL_ARMOR=1 python3 -B tests/gym.py "runs/local-$task/best.npz" \
    "local-$task" --n 4 --threads 1
  FL_ARMOR=1 python3 -B tests/air_review.py "evaluation/local-$task"
done
```

If you have the corresponding full checkpoints, use the matched floor test below. The last label switches off state carry at playback while loading the same checkpoint. After the separate cue test and this run finish, `tools/scorebook.py memory` extracts the two compact tables.

```bash
FL_GRIP=1 python3 -B tests/traction_test.py matched-grip \
  walk=runs/walk01/best.npz plain=runs/plain01/best.npz \
  instant=runs/instant01/best.npz trace=runs/trace01/best.npz \
  trace-clear=runs/trace01/best.npz
```

## Sprint practice and width

The public sprint example exercises the 21-output controller. The longer comparison requires the previous training checkpoint and the native landing build. Its checks verify the two initial actors against 512 observation vectors and compare the original weight blocks and critic. The training-only loss can change the learned weights. It does not run when racing.

```bash
export FL_LAND=1 FL_PACK=1
for run in speed02 speedwide
do
  args=()
  if [ "$run" = speedwide ]; then args+=(--wide); fi
  python3 -B src/record.py capacity "$run" --threads 6 --h 36 \
    --seed 61739 --updates 1000 --duration 288 --init runs/velocity01/1400.npz \
    --std .166 --endstd .076 --gamma .984 --lam .945 "${args[@]}"
done
python3 -B tests/width.py
python3 -B tests/trackmeet.py runs/speed02/best.npz capacity-same-short \
  --style capacity --guide .18 --acc 1.42 --t0 6.6 --iterations 224 --corrections 22 \
  --batch 12 --n 48 --seconds 16.6 --seed 694721 --threads 5 --speeds 6.45 7.50 --proof
unset FL_LAND FL_PACK
```

Use the exact [protocol](../EVALUATION.md) for the other comparisons. The wide run uses `speedwide/best` with the same settings. For the original use `velocity01/1400`, `--style velocity` and only 6.45. Use `--finish --seconds 24 --seed 409273` for distance. Output folder names are `capacity-{parent,same,wide}-{short,hundred}`. Once all six folders exist, `python3 -B tools/scorebook.py capacity` exports the selected measurements and model digests. Retain the full reports separately.

## Four-point transfer

Use the landing build, frozen start controller and selected original-width runner. Keep the two seeds separate. These commands write new trials and require the corresponding training checkpoints.

```bash
export FL_LAND=1
for actor in single transfer
do
  opts=(--top 6.45)
  if [ "$actor" = transfer ]; then
    opts=(--top 7.50 --runner runs/speed02/best.npz --begin 1.55 --transition 1.50)
  fi
  for group in short hundred
  do
    trial=(--seed 318723 --seconds 13)
    if [ "$group" = hundred ]; then trial=(--seed 783269 --seconds 23 --finish); fi
    python3 -B tests/starts.py runs/start01/0760.npz "transfer-$actor-$group" \
      --batch 12 --n 48 --gain .33 --t0 3 --iterations 224 --corrections 22 \
      --threads 5 "${opts[@]}" "${trial[@]}"
  done
done
python3 -B tools/scorebook.py transfer
unset FL_LAND
```

The initial hold lasts 21 decisions. Count release from the go signal to the first solver tick with both hand supports free. Track later hand strikes independently. The clean-start and lane checks still reject a fall. In the film the set position and the last 15 metres come from trial 0 of the same distance test.

## Braking and the continuous transition

Run 27 continues the 5.18 m/s runner with falling speed requests. The transition test gives the walking and running networks the same sensors and blends their requests by the requested speed alone. Both use the landing build. Every command except the last two writes a new directory.

```bash
export FL_LAND=1 FL_PACK=1
python3 -B src/record.py brake brake01 --n 192 --h 36 --threads 6 \
  --seed 57143 --updates 1200 --duration 400 --init runs/relay01/0480.npz \
  --std .24 --endstd .11 --gamma .982 --lam .943
unset FL_PACK
common=(--n 48 --batch 12 --threads 5 --seed 927431 --iterations 224 --corrections 22
  --top 5.18 --acc 1.42 --low .73 --high 1.10 --guide .18)
python3 -B tests/medley_test.py transition-48-parent --run runs/relay01/0480.npz --brake .90 "${common[@]}"
python3 -B tests/medley_test.py transition-48-brake --run runs/brake01/best.npz --brake .90 "${common[@]}"
python3 -B tests/medley_test.py transition-48-brake-112 --run runs/brake01/best.npz --brake 1.12 "${common[@]}"
python3 -B tools/scorebook.py transition
python3 -B tools/transition_chart.py
unset FL_LAND
```

Development trials use the default seed 3861 with `--n 12` or `--n 24` and other folder names. The test recomputes both networks and the blend at each decision, then replays every trial in a fresh world. The last command writes `evaluation/transition-48.html`, a playable side view and speed trace of the first trial of each runner.

## Hard stops

Runs 33 and 34 train a braking network behind the frozen run 27 sprint network. The test adds it with `--stop` and hands off by measured body speed with `--handoff body`. Every command except the last two writes a new directory.

```bash
export FL_LAND=1 FL_PACK=1 FL_LEAD=runs/brake01/best.npz
python3 -B src/record.py braker braker01 --n 192 --h 36 --threads 6 \
  --seed 91573 --updates 1200 --duration 460 --init runs/brake01/best.npz \
  --std .20 --endstd .10 --gamma .982 --lam .943
python3 -B src/record.py braker braker02 --n 192 --h 36 --threads 6 \
  --seed 91574 --updates 1200 --duration 460 --init runs/braker01/best.npz --level .5 \
  --std .16 --endstd .08 --gamma .982 --lam .943
unset FL_PACK FL_LEAD
common=(--n 48 --batch 12 --threads 6 --seed 927431 --iterations 224 --corrections 22
  --top 5.18 --acc 1.42 --low .73 --high 1.10 --guide .18 --run runs/brake01/best.npz)
net=runs/braker02/best.npz
python3 -B tests/medley_test.py stop-48-gentle "${common[@]}" --brake .90
python3 -B tests/medley_test.py stop-48-alone "${common[@]}" --brake 6.0
python3 -B tests/medley_test.py stop-48-alone-body "${common[@]}" --brake 6.0 --handoff body
python3 -B tests/medley_test.py stop-48-braker "${common[@]}" --brake 6.0 --handoff body --stop "$net"
python3 -B tests/medley_test.py stop-48-braker-hard "${common[@]}" --brake 8.0 --handoff body --stop "$net"
python3 -B tools/scorebook.py stopping
python3 -B tools/transition_chart.py stop
unset FL_LAND
```

Development trials use the default seed 3861 with `--n 12` or `--n 24` and other folder names. `src/halt.py`, `src/hardstop.py` and `src/steep.py` are the trainers of runs 28–32, which lost sprint speed. They take the same arguments as `brake`, with `FL_STOP` setting the reference ceiling of `hardstop`. The last command writes `evaluation/stop-48.html`, with the speed trace and a playable side view of the first trial with and without the braking network.

## Landing the backflip

Runs 35 to 40 teach the run 19 flip to land. They train on the landing build at the test's solver settings. `cushion` and `stick` are reward modules for `src/aerial.py`. `--land`, `--spin` and `--catch` add landing units, turn units and catch gains to the checkpoint named by `--init`. `--repeat 8` judges each candidate on one unvaried and seven varied starts, and `--stress 1.25` draws those starts a quarter wider than the tested spread. Every command except the last three writes a new directory.

```bash
export FL_LAND=1 FL_PACK=1
flip=(--task flip --h 91 --threads 6 --iterations 224 --corrections 22)
python3 -B src/record.py cushion cushion01 "${flip[@]}" --seed 40127 --n 96 --updates 400 --sigma .12 \
  --init runs/flip03/best.npz --level .3
python3 -B src/record.py cushion cushion02 "${flip[@]}" --seed 40129 --n 96 --updates 500 --sigma .16 \
  --init runs/flip03/best.npz --level .3 --land 5 --hold .6
python3 -B src/record.py stick stick01 "${flip[@]}" --seed 40131 --n 96 --updates 600 --sigma .14 \
  --init runs/cushion01/best.npz --level .3 --land 5 --hold .6
python3 -B src/record.py stick stick02 "${flip[@]}" --seed 40133 --n 192 --updates 400 --sigma .07 \
  --init runs/stick01/0240.npz --level .8 --repeat 4
python3 -B src/record.py stick spin01 "${flip[@]}" --seed 40137 --n 192 --updates 400 --sigma .09 \
  --init runs/stick01/0240.npz --level .8 --repeat 4 --spin 8
python3 -B src/record.py stick catch01 "${flip[@]}" --threads 8 --seed 40139 --n 384 --updates 300 --sigma .08 \
  --init runs/spin01/0240.npz --level 1.0 --repeat 8 --catch 1 --stress 1.25
unset FL_PACK
final=(--n 49 --seed 583417 --iterations 224 --corrections 22 --threads 4)
while read -r group net
do
  python3 -B tests/gym.py "$net" "flip-48-$group" "${final[@]}"
  python3 -B tests/air_review.py "evaluation/flip-48-$group"
done <<LIST
base runs/flip03/best.npz
reward runs/cushion01/best.npz
units runs/cushion02/best.npz
hold runs/stick01/0240.npz
robust runs/stick02/0200.npz
turn runs/spin01/0240.npz
catch runs/catch01/0180.npz
LIST
python3 -B tools/scorebook.py backflip
python3 -B tools/flip_chart.py frames
python3 -B tools/flip_chart.py page
PYTHONPATH=tools python3 -B tools/flip_video.py media/bel-backflip.mp4
unset FL_LAND
```

`--n 49` is the 48 varied starts and the unvaried one. Development trials use `--seed 6211 --n 33`, `--seed 6212 --n 97` or `--seed 6213 --n 193` and other folder names. `tests/air_review.py` recomputes every decision from the frozen weights, replays every motor request in a fresh world and fails unless both match the saved trial exactly. `tools/flip_chart.py` writes `evaluation/backflip.html`. `tools/flip_video.py` draws the same side view into a short silent film and needs Pillow and ffmpeg.

The fitted-body film of the landed backflip uses the private character and Blender, so it runs only on a configured machine. `tools/flip_plan.py` writes the shot list from the replayed 120 Hz trial, `render/film.py` renders the 248 frames and `tools/flip_cut.py` adds the captions and encodes the film.

## Obstacle course, flat run

Runs 41 to 46 train a braking network behind the frozen four-point start network named by `FL_LEAD`. `FL_TURN` sets the range of decisions after the release in which the request falls, and `FL_STRAIGHT` adds a cost for leaving the lane centre. `tests/circuit_test.py` runs the whole flat course from `src/circuit.py`, rebuilds every decision from the recorded states and replays each trial. Every command except the last two writes a new directory.

```bash
export FL_LAND=1 FL_PACK=1 FL_LEAD=runs/start01/0760.npz
train=(--n 192 --h 36 --threads 6 --duration 460 --gamma .982 --lam .943)
later=(--updates 1200 --level .5 --std .14 --endstd .07)
python3 -B src/record.py blockstop blockstop01 "${train[@]}" --seed 91581 --updates 1600 \
  --init runs/braker02/best.npz --std .20 --endstd .10
python3 -B src/record.py blockstop blockstop02 "${train[@]}" --seed 91582 --updates 1600 \
  --init runs/start01/0760.npz --std .20 --endstd .10
FL_TURN=72,106 python3 -B src/record.py blockstop blockstop03 "${train[@]}" "${later[@]}" --seed 91583 \
  --init runs/blockstop01/1320.npz
FL_TURN=72,106 python3 -B src/record.py blockstop blockstop04 "${train[@]}" "${later[@]}" --seed 91584 \
  --init runs/blockstop01/0960.npz
FL_STRAIGHT=.3 python3 -B src/record.py blockstop blockstop05 "${train[@]}" "${later[@]}" --seed 91585 \
  --init runs/blockstop01/1320.npz
FL_STRAIGHT=.6 python3 -B src/record.py blockstop blockstop06 "${train[@]}" "${later[@]}" --seed 91586 \
  --init runs/blockstop01/1320.npz
unset FL_PACK FL_LEAD
final=(--n 48 --seed 604187 --batch 12 --threads 5 --iterations 224 --corrections 22)
python3 -B tests/circuit_test.py course-48 "${final[@]}" --keep 0 1 2 3
python3 -B tests/circuit_test.py course-48-before "${final[@]}" --stop runs/braker02/best.npz
python3 -B tests/circuit_test.py course-48-hard "${final[@]}" --set drop=8
python3 -B tools/scorebook.py course
PYTHONPATH=tools python3 -B tools/course_video.py media/bel-course.mp4 \
  evaluation/course-48/pass.npz evaluation/course-48-before/first.npz
unset FL_LAND
```

Development trials use `--seed 7311`, `7312` or `7313` with `--n 24`, `48` or `96` and other folder names. `--set key=value` changes one entry of the plan in `src/circuit.py`, such as the brake point `box`, the rate `drop` at which the request falls there, the second brake point `ease` and its rate `soft`. `--stop` and the other network options swap one frozen network. Keep `--batch 12`: the same start in a different batch follows a slightly different path. `tools/course_video.py` draws a silent stick-figure film of one saved trial with its lane map and station marks, and needs Pillow and ffmpeg.

## Obstacle course, jump and backflip

Stage 3 runs on the arena build. `src/station.py` trains a standing jump behind the frozen walking network: the walker has the body for `--lead` decisions, walks to a mark and stops, and the skill has it for the rest. `--task trench` and `--task box` pick the obstacle and its score, and `--size` grows it from a fraction to full size over the run. `src/dismount.py` trains the flip inside the course plan from a stand in front of the box, behind the frozen walker and the frozen box jump named by `--mount`. `--ahead` and `--width` set where the weight should be heading at the landing, `--sight` adds the three flight readings with zero weights, `--free sight` holds the search to them and `--stress` widens the practice starts. `--course` gives the practice starts of either trainer the floor grip, motor strength and body weight ranges of the course's four-point starts. `src/vault.py` is the plan and `tests/vault_test.py` the test. Every command up to `unset FL_PACK` writes a new directory.

```bash
export FL_TRACK=1 FL_LAND=1 FL_PACK=1
jump=(--n 192 --h 187 --lead 96 --updates 400 --sigma .3 --repeat 4 --size 0 1)
python3 -B src/record.py station box01 --task box --seed 52013 "${jump[@]}" --threads 7
python3 -B src/record.py station trench02 --task trench --seed 52017 "${jump[@]}" --threads 6
full=(--h 187 --lead 96 --size 1 1 --level 1)
python3 -B src/record.py station box02 --task box --init runs/box01/0380.npz --seed 52027 --n 192 "${full[@]}" \
  --updates 200 --sigma .06 --threads 6 --repeat 8 --stress 1.25
wide=(--n 384 "${full[@]}" --updates 150 --sigma .06 --repeat 16 --course --validate 10)
python3 -B src/record.py station trench03 --task trench --init runs/trench02/0280.npz --seed 52063 "${wide[@]}" --threads 8
python3 -B src/record.py station box03 --task box --init runs/box02/0080.npz --seed 52065 "${wide[@]}" --threads 7
python3 -B src/record.py station box04 --task box --init runs/box03/0130.npz --seed 52069 --n 288 "${full[@]}" \
  --updates 150 --sigma .04 --threads 5 --repeat 12 --course --validate 10

python3 -B src/record.py dismount dismount01 --mount runs/box01/0280.npz --init runs/catch01/0180.npz --seed 52021 \
  --n 192 --h 352 --updates 300 --sigma .12 --threads 7 --repeat 4
python3 -B src/record.py dismount dismount02 --mount runs/box01/0380.npz --init runs/dismount01/0040.npz --seed 52023 \
  --n 192 --h 382 --updates 300 --sigma .10 --threads 7 --repeat 4
later=(--mount runs/box02/0080.npz --n 192 --h 382 --repeat 8)
python3 -B src/record.py dismount dismount04 "${later[@]}" --init runs/dismount02/0100.npz --seed 52031 --updates 240 --sigma .05 --threads 8
python3 -B src/record.py dismount dismount05 "${later[@]}" --init runs/dismount04/0040.npz --seed 52037 --updates 240 --sigma .05 --threads 7
aim=(--ahead .17 --width .12 --spin 0)
python3 -B src/record.py dismount dismount06 "${later[@]}" "${aim[@]}" --init runs/dismount05/0060.npz --seed 52041 \
  --updates 300 --sigma .05 --threads 8
python3 -B src/record.py dismount dismount09 "${later[@]}" "${aim[@]}" --init runs/dismount06/0120.npz --seed 52053 \
  --updates 300 --sigma .04 --threads 7 --sight --free all --stress 1.2
quiet=(--n 480 --h 382 --repeat 20 --validate 10 "${aim[@]}")
python3 -B src/record.py dismount dismount11 --mount runs/box02/0080.npz "${quiet[@]}" --init runs/dismount09/0060.npz --seed 52061 \
  --updates 80 --sigma .05 --threads 12 --free sight
python3 -B src/record.py dismount dismount12 --mount runs/box03/0130.npz "${quiet[@]}" --init runs/dismount11/0020.npz --seed 52067 \
  --updates 70 --sigma .03 --threads 10 --free all --course
last=(--mount runs/box04/0140.npz --init runs/dismount12/0060.npz --n 480 --h 382 --repeat 20 --validate 5 --width .12 --spin 0)
python3 -B src/record.py dismount dismount13 "${last[@]}" --seed 52071 --updates 30 --sigma .03 --threads 8 --ahead .21 --free all --course
python3 -B src/record.py dismount dismount14 "${last[@]}" --seed 52073 --updates 30 --sigma .03 --threads 8 --ahead .17 --free all --course
unset FL_PACK
```

`dismount01`, `02`, `04`, `05`, `09` and `11` were stopped by hand after updates 49, 164, 143, 82, 134 and 48. Each checkpoint named above was saved before its run stopped. A run stopped by hand has no run number and no chapter in the recording catalog. The ten that finished are runs 47 to 56 in the order `box01`, `trench02`, `box02`, `dismount06`, `trench03`, `box03`, `box04`, `dismount12`, `dismount13`, `dismount14`. The code changed between these lessons, and each run's `config.json` records what it used: `dismount01` and `02` stopped the walker 10 cm short of the far end of the box, the later ones 7 cm, and `dismount04` still scored the landing with the flat-floor measure.

Pick checkpoints on development starts. The trainer's own 17 validation starts cannot rank them, and neither can one count of 48.

```bash
python3 -B tests/station_screen.py trench runs/trench03/0150.npz --course --n 192 --seed 88131
python3 -B tests/station_screen.py box runs/box04/0140.npz --course --n 192 --seed 88131
python3 -B tests/dismount_screen.py runs/dismount14/0015.npz --mount runs/box04/0140.npz --course --seed 9921
python3 -B tests/vault_test.py vault-dev --n 48 --seed 7312 --batch 12
python3 -B tests/vault_test.py stand-dev --stand --n 48 --seed 7411 --set trench=1.0 block=3.0
```

`tests/station_screen.py` counts jumps that pass the training rules and stay up, at full size. `tests/dismount_screen.py` counts flips that stand behind the frozen walker and the box jump named by `--mount`. The other pick seeds were 88132 for the jumps and 9922 for the flip, and the fresh ones 88133, 88134, 9923 and 9924. `--stand` starts a development chain from a stand in front of the trench and skips the flat run. `--trench`, `--mount` and `--flip` swap one frozen network, and `--set key=value` changes one entry of the plan in `src/vault.py`.

The final test and its three controls share one seed. `tools/blind.py` writes the copy of the flip with its flight readings off. The last two commands rewrite their outputs.

```bash
final=(--n 48 --seed 815263 --batch 12 --threads 4)
python3 -B tests/vault_test.py vault-48 "${final[@]}" --keep 0 1 2 3
python3 -B tests/vault_test.py vault-48-narrow "${final[@]}" \
  --trench runs/trench02/0280.npz --mount runs/box02/0080.npz --flip runs/dismount11/0020.npz
PYTHONPATH=src python3 -B tools/blind.py runs/dismount14/0015.npz checks/flip-blind.npz
python3 -B tests/vault_test.py vault-48-blind "${final[@]}" --flip checks/flip-blind.npz
python3 -B tests/vault_test.py vault-48-before "${final[@]}" --flip runs/catch01/0180.npz
python3 -B tools/scorebook.py vault
PYTHONPATH=tools python3 -B tools/vault_video.py media/bel-course-3.mp4 evaluation/vault-48/pass.npz
unset FL_TRACK FL_LAND
```

Keep `--batch 12` here too. `tools/vault_video.py` draws a silent stick-figure film of one saved trial with the trench, the box, the lane map and the station marks, and needs Pillow and ffmpeg.

### After the course test

Development after the counted test. Runs 57 and 58 are `trench04` and `dismount16`. `--h 216` gives the jump trainer the 120 skill decisions the course plan holds a jump for; the earlier lessons scored 91. `--heft` adds the body reading to the flip: the fastest upward speed of the centre of mass while the jump onto the box had the body, centred and scaled by `air.RISE`, with 84 weights of its own on the twelve launch units that start at zero. `--free heft` holds the search to them. `--weak` moves a share of the course-range practice starts to weak motors under a heavy body.

```bash
export FL_TRACK=1 FL_LAND=1 FL_PACK=1
python3 -B src/record.py station trench04 --task trench --init runs/trench03/0150.npz --seed 52075 --n 384 --h 216 --lead 96 \
  --updates 120 --sigma .05 --threads 12 --repeat 16 --size 1 1 --level 1 --course --validate 10
flip=(--mount runs/box04/0140.npz --init runs/dismount14/0015.npz --n 480 --h 382 --threads 12 --repeat 20 --validate 5 \
  --ahead .17 --width .12 --spin 0 --course)
python3 -B src/record.py dismount dismount15 "${flip[@]}" --seed 52076 --updates 60 --sigma .03 --free all --weak .5
python3 -B src/record.py dismount dismount16 "${flip[@]}" --seed 52077 --updates 60 --sigma .05 --heft --free heft
unset FL_PACK
```

`dismount15` was stopped by hand after update 17 and has no run number. The plan in `src/vault.py` still names the three networks of the counted test. These development runs put a `trench04` checkpoint in front of them on seeds 7312 to 7315, and the fresh trench screen used seeds 88135 and 88136.

```bash
python3 -B tests/station_screen.py trench runs/trench04/0090.npz runs/trench03/0150.npz --course --n 192 --seed 88135
python3 -B tests/vault_test.py vault-dev --n 48 --seed 7314 --batch 12 \
  --trench runs/trench04/0090.npz --mount runs/box04/0140.npz --flip runs/dismount14/0015.npz
python3 -B tests/dismount_screen.py runs/dismount16/0050.npz --mount runs/box04/0140.npz --course --seed 9923
unset FL_TRACK FL_LAND
```

The counted tests of both course stages ran the networks through `local/blas.so`. These two commands run the same starts with NumPy's multiply. They are a check of how far a count moves with the rounding, not counted tests: the flat course ran 45 clean against 46, and the course with the trench, the box and the flip 46 against 41. A checkout without `local/blas.so` takes the NumPy path by default, so it reproduces these two and not the recorded trial tables.

```bash
FL_NUMPY_ONLY=1 FL_LAND=1 python3 -B tests/circuit_test.py course-48-numpy \
  --n 48 --seed 604187 --batch 12 --threads 5 --iterations 224 --corrections 22
FL_NUMPY_ONLY=1 FL_TRACK=1 FL_LAND=1 python3 -B tests/vault_test.py vault-48-numpy --n 48 --seed 815263 --batch 12 --threads 4
```

## Data and assets

- [Jolt Physics](https://github.com/jrouwe/JoltPhysics) is a separate dependency. [JOLT-LICENSE.txt](../JOLT-LICENSE.txt) applies to Jolt.
- The optional fly experiment uses connectivity from the [FlyWire Consortium, FAFB v783](https://zenodo.org/records/10676866) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) and a pinned [neuron annotations table](https://github.com/flyconnectome/flywire_annotations/tree/a83b2776d60d5764cef36b927f5f9679c16c47a2/supplemental_files). We selected a subnetwork, grouped cells by role and approximated signs and response dynamics. See [source files and checksums](../fly/sources.json). The raw tables are excluded. Running `fly/acquire.py` explicitly contacts the dataset hosts. It is unnecessary for either dense policy.
- The six-world diagram uses the physics state. The fitted film scripts additionally expect private character geometry, shot plans, fitted measurements, recordings and studio inputs. Those inputs and the machine-specific production launcher are excluded. No native libraries, rendered footage or training archives are part of the public checkout.
- These settings and tests describe a simulated character. They do not qualify real hardware.
