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
