"""Write the cut list for the fitted-body film of the standing backflip.

Usage, from the repository root after `tools/flip_chart.py frames`:
    python3 -B tools/flip_plan.py
It copies the replayed 120 Hz trial to takes/backflip-120.npz and writes plans/backflip.json for render/film.py.
Two shots with a fixed camera each: the whole trial in real time, then take-off to standing at quarter speed from the side.
Every frame is one recorded physics sample. Nothing is interpolated.
"""
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TRIAL = ROOT/"evaluation/flip-48-catch/nominal-120.npz"
TAKE = "takes/backflip-120.npz"
HZ = 120
WRIST = [11., -3., -20.]      # one fixed glove mount for the whole film. It keeps the fitted fingers clear of the knees in the tuck


def main():
    (ROOT/"takes").mkdir(exist_ok=True)
    shutil.copyfile(TRIAL, ROOT/TAKE)
    with np.load(ROOT/TAKE) as f:
        z = f["state"]
        assert int(f["settings"][1]) == HZ
    hip = z[:, 0, :3]
    centre = [float(hip[:, 0].mean()), float(.5*(hip[:, 1].min() + hip[:, 1].max()))]

    def camera(yaw, height, distance):
        return dict(focus=centre+[1.09], anchor=centre+[0.], yaw=yaw, height=height, distance=distance, elevation=5.)
    wide, side = camera(58., 2.56, 6.4), camera(90., 2.56, 6.4)
    shots = [dict(tag="real", index=k, source=TAKE, camera=wide, rate=1, physical_hz=HZ, elapsed_s=k/HZ, wrist=WRIST)
             for k in range(0, round(3.2*HZ)+1, 4)]
    shots += [dict(tag="slow", index=k, source=TAKE, camera=side, rate=.25, physical_hz=HZ, elapsed_s=k/HZ, wrist=WRIST)
              for k in range(round(.15*HZ), round(1.40*HZ)+1)]
    plan = dict(title="Standing backflip", fps=30, source="evaluation/flip-48-catch/nominal.npz", recording=TAKE,
                replay_sha256=hashlib.sha256((ROOT/TAKE).read_bytes()).hexdigest(), network="runs/catch01/0180.npz", wrist_mount_deg=WRIST,
                shots=shots, cuts=[i for i in range(1, len(shots)) if shots[i]["tag"] != shots[i-1]["tag"]])
    out = ROOT/"plans/backflip.json"
    out.write_text(json.dumps(plan, indent=1)+"\n", encoding="utf8", newline="\n")
    print(out, len(shots), "shots, cut at", plan["cuts"], "centre", np.round(centre, 3))


if __name__ == "__main__":
    main()
