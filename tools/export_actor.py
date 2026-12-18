"""Export only the inference weights and a few input/output examples."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from body import NAMES, LO, HI
from env import BASE, SCALE, OBS_MIRROR, OBS_SIGN, MOTOR_MIRROR, MOTOR_SIGN, sense
from learning import load


def export(skill):
    if skill == "walk":
        checkpoint = Path("runs/walk01/best.npz")
        trial = Path("evaluation/baseline/push-00-first.npz")
        frames = [1, 38, 84, 114, 178]
        scale, gain = SCALE, 0.4
    else:
        import relay
        import sprint
        checkpoint = Path("runs/relay01/0480.npz")
        trial = Path("evaluation/relay-precision/pace-518-first.npz")
        frames = [1, 62, 141, 174, 264]
        scale, gain = sprint.SPEED_SCALE, 0.48

    actor = load(checkpoint)
    with np.load(trial, allow_pickle=False) as file:
        data = dict(file)
    assert str(data.get("actor", data.get("model"))) == str(checkpoint)
    ix = np.array(frames)
    state, last = data["state"][ix-1], data["desired"][ix-1]
    phase = data["clock"][ix-1]
    if skill == "walk":
        obs, _ = sense(state, last, data["speed"], phase)
    else:
        obs, _ = relay.observe(state, last, data["pace"][ix], phase, data["bearing"][ix])
    raw = data["raw"][ix]
    assert np.max(abs(raw-actor.call(obs))) < 5.e-6
    expected = last + gain*(np.clip(BASE+scale*np.clip(raw, -2.5, 2.5), LO, HI)-last)
    assert np.array_equal(expected, data["desired"][ix])
    examples = [
        dict(step=k, sensors=x.tolist(), previous=q.tolist(),
             action=a.tolist(), target=y.tolist())
        for k, x, q, a, y in zip(frames, obs, last, raw, expected)
    ]
    def mirror(order, sign):
        return dict(order=order.tolist(), sign=sign.tolist())

    with np.load(checkpoint, allow_pickle=False) as saved:
        result = dict(
            format=1, skill=skill, axes=NAMES, dimensions=actor.dims,
            checkpoint=checkpoint.as_posix(),
            source_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            update=int(saved["update"]), steps=int(saved["steps"]),
            fixture=trial.as_posix(), examples=examples,
            sensors=mirror(OBS_MIRROR, OBS_SIGN), motors=mirror(MOTOR_MIRROR, MOTOR_SIGN),
            servo=dict(base=BASE.tolist(), scale=scale.tolist(), lo=LO.tolist(),
                       hi=HI.tolist(), gain=gain, limit=2.5),
            layers=[dict(matrix=w.tolist(), bias=b.tolist()) for w,b in zip(actor.p[::2],actor.p[1::2])],
        )
    out = Path("examples") / (skill + ".json")
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(result, allow_nan=False, separators=(",", ":"))+"\n", encoding="utf8")
    print(out, sum(x.size for x in actor.p), "parameters", len(examples), "samples")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("skill", choices=("walk", "sprint"))
    export(**vars(parser.parse_args()))
