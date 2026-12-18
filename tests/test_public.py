"""Small tests for an ordinary checkout. No Jolt, private assets or network."""
import csv
import math
from pathlib import Path
from statistics import mean
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"tools"))
from predict import load, mirror, predict


def rows(name):
    with (ROOT/"results"/(name+".csv")).open(newline="", encoding="utf8") as f:
        return list(csv.DictReader(f))


class PublicChecks(unittest.TestCase):
    def test_inference(self):
        for skill in ("walk", "sprint"):
            model = load(skill)
            self.assertEqual([128, 96, 80, 21], model["dimensions"])
            count = 0
            for i, layer in enumerate(model["layers"]):
                a, b = model["dimensions"][i:i+2]
                self.assertEqual(len(layer["matrix"]), a)
                self.assertEqual(len(layer["bias"]), b)
                self.assertTrue(all(len(r) == b for r in layer["matrix"]))
                count += (a+1)*b
            self.assertEqual(21845, count)
            self.assertEqual(5, len(model["examples"]))
            for ex in model["examples"]:
                raw, target = predict(model, ex["sensors"], ex["previous"])
                for values, key in ((raw, "action"), (target, "target")):
                    self.assertEqual(21, len(values))
                    for predicted, recorded in zip(values, ex[key], strict=True):
                        self.assertAlmostEqual(predicted, recorded, delta=5e-6)
                rev = mirror(ex["sensors"], model["sensors"])
                last = mirror(ex["previous"], model["motors"])
                self.assertEqual(mirror(rev, model["sensors"]), ex["sensors"])
                flipped, _ = predict(model, rev, last)
                for x, y in zip(raw, mirror(flipped, model["motors"]), strict=True):
                    self.assertAlmostEqual(x, y, delta=1e-11)

    def test_bad_inputs(self):
        model = load("sprint")
        for bad in ([0.]*127, [0.]*129, [math.nan]*128, [math.inf]*128):
            with self.assertRaises(ValueError):
                predict(model, bad, [0.]*21)
        with self.assertRaises(ValueError):
            predict(model, [0.]*128, [0.]*20)

    def test_matched_shoves(self):
        data = rows("balance")
        self.assertEqual(1536, len(data))
        reference = {}
        for actor, expected in {"baseline": [96,96,94,16], "fly": [96,96,79,3],
                                "shuffle": [95,95,84,5], "wide": [96,96,84,4]}.items():
            for impulse, passes in zip((0,18,32,65), expected):
                trials = [r for r in data if r["actor"] == actor and int(r["impulse_Ns"]) == impulse]
                self.assertEqual(list(range(96)), [int(r["id"]) for r in trials])
                self.assertEqual(sum(int(r["success"]) for r in trials), passes)
                for r in trials:
                    self.assertEqual("0", r["resets"])
                    self.assertEqual(r["command"], reference.setdefault(r["id"],r["command"]))

    def test_sprint(self):
        data = rows("sprint")
        self.assertEqual(list(range(48)), [int(r["id"]) for r in data])
        for row in data:
            self.assertEqual("1", row["passed"])
            self.assertEqual("0", row["nonboot_contacts"])
            self.assertLess(float(row["peak_lateral_m"]), .61)
            self.assertLess(float(row["gap_step_ms"]), 8.)
            self.assertGreater(float(row["air_share"]), .095)
            delta = abs(float(row["R_step_ms"])-float(row["L_step_ms"]))
            self.assertAlmostEqual(delta, float(row["gap_step_ms"]), places=8)
        self.assertAlmostEqual(4.794, mean(float(r["speed_mps"]) for r in data), places=3)
        self.assertAlmostEqual(3.13, mean(float(r["gap_step_ms"]) for r in data), places=2)

    def test_steering(self):
        data = rows("steering")
        self.assertEqual(len(data), 384)
        for demand in ("turn", "demo", "straight", "stop"):
            new = [r for r in data if r["phase"] == "after" and r["demand"] == demand]
            self.assertEqual(list(range(48)), [int(r["id"]) for r in new])
            self.assertEqual(48, sum(int(r["success"]) for r in new))

    def test_track_starts(self):
        data = rows("starts")
        self.assertEqual(len(data), 288)
        for name, counts in [("fourpoint", (44, 45)), ("fourpoint-matched", (48, 48)),
                             ("fourpoint-ground", (48, 48))]:
            for finish in (0, 1):
                group = [r for r in data if r["setting"] == name and int(r["finish"]) == finish]
                self.assertEqual(list(range(48)), [int(r["id"]) for r in group])
                self.assertEqual(counts[finish], sum(int(r["good"]) for r in group))
                for i, r in enumerate(group):
                    self.assertEqual(i % 2, int(r["side"]))
                    self.assertEqual("True", r["identical"])
                    for k in ("four", "ready", "clean", "rear_first", "running"):
                        self.assertEqual("1", r[k])
                    self.assertLess(float(r["rear_ms"]), float(r["front_ms"]))
                    self.assertGreater(float(r["hip_above_shoulders_m"]), 0.)
                    self.assertGreater(float(r["stagger_m"]), .35)
                    if r["good"] == "1":
                        self.assertLessEqual(float(r["lateral_m"]), .61)
                if name == "fourpoint-ground" and finish:
                    self.assertAlmostEqual(17.831, mean(float(r["time100_s"]) for r in group), places=3)

    def test_rate_and_torque(self):
        data = rows("pace")
        for name, passed, lane in [("clock30", 48, 48), ("clock60", 47, 46)]:
            group = [r for r in data if r["test"] == name]
            self.assertEqual(list(range(48)), [int(r["id"]) for r in group])
            self.assertEqual(passed, sum(int(r["passed"]) for r in group))
            self.assertEqual(lane, sum(int(r["clean"]) for r in group))
            self.assertTrue(all(r["identical"] == "True" for r in group))
        loads = rows("motors")
        for rate in ("30", "60"):
            axes = {r["name"]: float(r["near_limit"]) for r in loads if r["hz"] == rate}
            self.assertEqual(len(axes), 21)
            self.assertEqual(set(sorted(axes, key=axes.get, reverse=True)[:2]), {"R hip pitch", "L hip pitch"})

    def test_direction_memory(self):
        data = rows("recall")
        self.assertEqual(len(data), 288)
        for delay in (.5, 3., 10.):
            for erased in (0, 1):
                group = [r for r in data if float(r["delay_s"]) == delay and int(r["erased"]) == erased]
                self.assertEqual(48, len(group))
                by_id = {(int(r["id"]), int(r["cue"])): r for r in group}
                for i in range(24):
                    a, b = (by_id[i, cue] for cue in (-1, 1))
                    for row in (a, b):
                        self.assertEqual("True", row["identical_to_go"])
                        self.assertEqual("True", row["replay"])
                        good = (int(row["uptime"]) and float(row["signed_travel_m"]) > 1.24
                                and float(row["signed_yaw_rad"]) > .76)
                        self.assertEqual(int(row["passed"]), int(good))
                    self.assertEqual([1-erased, 1], [int(a["passed"]), int(b["passed"])])
                    if erased:
                        for name in ("signed_travel_m", "signed_yaw_rad"):
                            self.assertEqual(float(a[name]), -float(b[name]))

    def test_grip_pairing(self):
        data = rows("grip")
        self.assertEqual(len(data), 2400)
        for scene in ("dry", "mild", "slick", "ice", "shove"):
            trial = {}
            for model in ("walk", "plain", "instant", "trace", "trace-clear"):
                group = [r for r in data if r["model"] == model and r["scene"] == scene]
                self.assertEqual(list(range(96)), [int(r["id"]) for r in group])
                expected = {"walk": 15, "plain": 93, "instant": 91, "trace": 94, "trace-clear": 92}
                self.assertEqual(expected[model] if scene == "ice" else 96,
                                 sum(int(r["pass_120"]) for r in group))
                for r in group:
                    cue = tuple(r[k] for k in ("onset", "changed", "low_mu", "impulse", "command"))
                    self.assertEqual(trial.setdefault(r["id"], cue), cue)
                    self.assertEqual("True", r["replay"])
                    self.assertEqual(scene == "dry", int(r["onset"]) < 0)
                    self.assertEqual(scene == "dry", int(r["changed"]) == 0)
                    self.assertAlmostEqual(14. if scene == "shove" else 0., float(r["impulse"]), places=4)
                    if int(r["pass_120"]):
                        self.assertEqual("0", r["fall"])
                        self.assertEqual("1", r["finish"])
                        self.assertGreaterEqual(int(r["steps"]), 9)
                        self.assertGreater(float(r["metres"]), 8 * .62 * float(r["command"]))
                        self.assertLess(abs(float(r["side"])), .75)

    def test_sprint_capacity(self):
        import json
        reports = json.loads((ROOT/"results/capacity.json").read_text(encoding="utf8"))
        self.assertEqual(6, len(reports))
        data = rows("capacity")
        self.assertEqual(len(data), sum(48 * len(r["speeds"]) for r in reports))
        for group, seed in (("short", 694721), ("hundred", 409273)):
            tests = [r for r in reports if r["group"] == group]
            self.assertEqual(["parent","same","wide"], [r["actor"] for r in tests])
            self.assertEqual([21845, 21845, 43957], [r["actor_parameters"] for r in tests])
            self.assertEqual({seed}, {r["seed"] for r in tests})
            self.assertEqual(1, len({r["starts_sha256"] for r in tests}))
            for case in tests:
                self.assertEqual(6.45, case["speeds"][0])
                for speed in case["speeds"]:
                    trials = [r for r in data if r["group"] == group and r["actor"] == case["actor"]
                              and float(r["request"]) == speed]
                    self.assertEqual(list(range(48)), [int(r["id"]) for r in trials])
                    for row in trials:
                        self.assertEqual("True", row["identical"])
                        self.assertAlmostEqual(float(row["mph"]), 2.236936292*float(row["speed_mps"]), places=6)
                        lane = int(row["passed"]) and float(row["peak_lateral_m"]) <= .61
                        self.assertEqual(int(row["lane"]), int(lane))
                        self.assertGreaterEqual(float(row["hip_pitch_near_cap"]), 0.)
                        self.assertLessEqual(float(row["hip_pitch_near_cap"]), 1.)
                        if int(row["passed"]):
                            self.assertEqual(0, int(row["nonboot_contacts"]))
                            self.assertGreater(float(row["air_share"]), .095)
                            self.assertLess(float(row["toe_slip_mps"]), .2)
                            self.assertGreater(float(row["speed_mps"]), 1.85)
                            if group == "hundred":
                                self.assertTrue(0. < float(row["time100_s"]) <= 24.)

    def test_sprint_transfer(self):
        import json
        reports = json.loads((ROOT/"results/transfer.json").read_text(encoding="utf8"))
        self.assertEqual(4, len(reports))
        data = rows("transfer")
        self.assertEqual(192, len(data))
        self.assertEqual(1, len({r["model_sha256"] for r in reports}))
        for group, seed in (("short", 318723), ("hundred", 783269)):
            cases = [r for r in reports if r["group"] == group]
            self.assertEqual(["single","transfer"], [r["actor"] for r in cases])
            self.assertEqual({seed}, {r["seed"] for r in cases})
            self.assertEqual(1, len({r["starts_sha256"] for r in cases}))
            earlier = {}
            for case in cases:
                self.assertEqual(bool(case["runner_sha256"]), case["actor"] == "transfer")
                trials = [r for r in data if r["group"] == group and r["actor"] == case["actor"]]
                self.assertEqual(list(range(48)), [int(r["id"]) for r in trials])
                for row in trials:
                    self.assertEqual("True", row["identical"])
                    ident = int(row["id"])
                    self.assertEqual(ident%2, int(row["side"]))
                    early = [row[k] for k in ("release_ms","front_ms","rear_ms","lean_150_400ms","first_second_m")]
                    self.assertEqual(early, earlier.setdefault(ident, early))
                    lifted, last = float(row["release_ms"]), float(row["last_hand_contact_ms"])
                    self.assertEqual(int(row["hand_returned"]), int(last > lifted))
                    if last > 235:
                        self.assertEqual("0", row["good"])
                    self.assertEqual(int(row["good"]), int(row["lane"]) * int(row["clean"]))
                    if int(row["good"]):
                        self.assertEqual("1", row["four"])
                        self.assertEqual("1", row["rear_first"])
                        self.assertLess(float(row["rear_ms"]), float(row["front_ms"]))
                        self.assertGreater(float(row["flight"]), .095)
                        self.assertLessEqual(float(row["lateral_m"]), .61)
                        if group == "hundred":
                            self.assertTrue(0. < float(row["time100_s"]) <= 23.)

    def test_highlight_index(self):
        def read_plan(name):
            path = ROOT/"plans"/(name+".txt")
            return [line.split("|") for line in path.read_text(encoding="utf8").splitlines() if line.strip()]
        runs = read_plan("training")
        order = [r[1] for r in runs]
        self.assertEqual(len(order), len(set(order)))
        self.assertEqual(list(range(1, len(order)+1)), [int(r[0].split("-")[0]) for r in runs])
        for volume, selected in (("volume1", order[:17]), ("volume2", order[17:])):
            clips = read_plan(volume)
            self.assertEqual(selected, list(dict.fromkeys(x[0] for x in clips)))
            self.assertEqual(len(clips), len({tuple(x[:3]) for x in clips}))
            for run, camera, trial, skip, size, title, caption, angle in clips:
                self.assertTrue(0 <= int(camera) < 6 and int(trial) >= 1)
                self.assertTrue(int(skip) >= 0 and int(size) >= 1)
                self.assertTrue(title and caption and math.isfinite(float(angle)))

    def test_first_volume(self):
        data = rows("first-17")
        self.assertEqual(list(range(1,18)), [int(r["chapter"]) for r in data])
        for r in data:
            self.assertEqual(int(r["frames"])*int(r["worlds"]), int(r["decisions"]))
        for field, total in (("frames", 779980), ("attempts", 34765),
                             ("episodes", 1008470), ("decisions", 140496000)):
            self.assertEqual(sum(int(r[field]) for r in data), total)


if __name__ == "__main__":
    unittest.main()
