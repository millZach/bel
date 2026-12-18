# Run Bel locally

Use the [quick start](../README.md) for a portable, single-decision example. The commands below run from the repository root in Bash. All names here are new experiment directories. Use different names if you repeat a command.

## Native physics

The test system uses 64-bit Linux, an x86-64 CPU with AVX2 and FMA, g++ with C++20 and OpenMP, Python 3.14 and NumPy. Jolt Physics 5.6.0 is a separately installed dependency. The native build needs its headers and a position-independent Release static library. Set `JOLT_HOME` to the prefix containing `include/Jolt/Jolt.h` and `lib/libJolt.a`, or use `local/Jolt`. Match the CPU, object stream and precision flags in [build.sh](../build.sh). A mismatched Jolt configuration may fail to link or initialize.

```bash
export PYTHONPATH=src:tests
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
unset FL_TRACK FL_ARMOR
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

## Data and assets

- [Jolt Physics](https://github.com/jrouwe/JoltPhysics) is a separate dependency. [JOLT-LICENSE.txt](../JOLT-LICENSE.txt) applies to Jolt.
- The optional fly experiment uses connectivity from the [FlyWire Consortium, FAFB v783](https://zenodo.org/records/10676866) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) and a pinned [neuron annotations table](https://github.com/flyconnectome/flywire_annotations/tree/a83b2776d60d5764cef36b927f5f9679c16c47a2/supplemental_files). We selected a subnetwork, grouped cells by role and approximated signs and response dynamics. See [source files and checksums](../fly/sources.json). The raw tables are excluded. Running `fly/acquire.py` explicitly contacts the dataset hosts. It is unnecessary for either dense policy.
- The six-world diagram uses the physics state. The fitted film scripts additionally expect private character geometry, shot plans, fitted measurements, recordings and studio inputs. Those inputs and the machine-specific production launcher are excluded. No native libraries, rendered footage or training archives are part of the public checkout.
- These settings and tests describe a simulated character. They do not qualify real hardware.
