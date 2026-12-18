"""Run one control decision with just the Python standard library.

Inputs and outputs use the ordering in src/sense.hpp and src/body.py.
Output targets are joint angles in radians, before physics and torque limiting.
"""
import argparse
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load(skill):
    if skill not in ("walk", "sprint"):
        raise ValueError("Choose walk or sprint")
    path = ROOT / "examples" / (skill + ".json")
    return json.loads(path.read_text(encoding="utf8"))


def mirror(x, spec):
    return [x[i]*s for i, s in zip(spec["order"], spec["sign"])]


def forward(layers, x):
    for i, layer in enumerate(layers):
        x = [
            bias + math.fsum(v*w for v, w in zip(x, column))
            for bias, column in zip(layer["bias"], zip(*layer["matrix"]))
        ]
        if i < len(layers)-1:
            x = list(map(math.tanh, x))
    return x


def predict(model, sensors, previous):
    if len(sensors) != 128 or len(previous) != 21:
        raise ValueError("Expected 128 readings and 21 previous servo targets")
    if not all(math.isfinite(v) for v in (*sensors, *previous)):
        raise ValueError("Readings and targets must be finite")
    left = forward(model["layers"], sensors)
    right = forward(model["layers"], mirror(sensors, model["sensors"]))
    raw = [(a+b)/2 for a, b in zip(left, mirror(right, model["motors"]))]
    servo = model["servo"]
    targets = []
    for j, command in enumerate(raw):
        control = max(-servo["limit"], min(servo["limit"], command))
        desired = servo["base"][j]+servo["scale"][j]*control
        limited = max(servo["lo"][j], min(servo["hi"][j], desired))
        targets.append(previous[j]+servo["gain"]*(limited-previous[j]))
    return raw, targets


def restore(model, path):
    # NumPy is needed only to save the original simulator's checkpoint format.
    import numpy as np
    weights = [m[k] for m in model["layers"] for k in ("matrix", "bias")]
    arrays = {f"ap{i}": np.asarray(a, dtype=np.float32) for i, a in enumerate(weights)}
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as out:
        np.savez_compressed(out, asize=model["dimensions"], update=model["update"],
                            steps=model["steps"], **arrays)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("skill", choices=("walk", "sprint"), default="walk", nargs="?")
    parser.add_argument("--sample", type=int, choices=range(5), default=3)
    parser.add_argument("--save-actor", type=Path, help="Save an inference-only .npz file. Requires NumPy.")
    args = parser.parse_args()
    model = load(args.skill)
    sample = model["examples"][args.sample]
    raw, target = predict(model, sample["sensors"], sample["previous"])
    print(f"Bel  /  {args.skill}  /  control step {sample['step']}  /  30 Hz")
    print(f"{'Axis':18}   {'Previous':>10}   {'Next (rad)':>10}   {'Next (deg)':>10}")
    for name, a, b in zip(model["axes"], sample["previous"], target):
        print(f"{name:18}   {a:10.5f}   {b:10.5f}   {math.degrees(b):10.2f}")
    error = max(abs(value-expected) for value, expected in zip(target, sample["target"]))
    print(f"Maximum error against the saved simulator targets  {error:.3g} rad")
    if error > 5e-6:
        raise SystemExit("Prediction differs from reference")
    if args.save_actor:
        restore(model, args.save_actor)


if __name__ == "__main__":
    main()
