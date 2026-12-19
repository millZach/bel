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

    def test_transitions(self):
        import json
        reports = json.loads((ROOT/"results/transition.json").read_text(encoding="utf8"))
        self.assertEqual(["parent","brake","brake-112"], [r["group"] for r in reports])
        self.assertEqual([.9, .9, 1.12], [r["brake"] for r in reports])
        self.assertEqual({927431}, {r["seed"] for r in reports})
        self.assertEqual(1, len({r["starts_sha256"] for r in reports}))
        self.assertEqual(1, len({r["walk_sha256"] for r in reports}))
        self.assertEqual(reports[1]["run_sha256"], reports[2]["run_sha256"])
        self.assertNotEqual(reports[0]["run_sha256"], reports[1]["run_sha256"])
        data = rows("transition")
        self.assertEqual(144, len(data))
        passed, first_walk = {}, {}
        for report in reports:
            trials = [r for r in data if r["group"] == report["group"]]
            self.assertEqual(list(range(48)), [int(r["id"]) for r in trials])
            self.assertEqual(report["actions_verified"], 48*21*round(30*report["seconds"]))
            passed[report["group"]] = sum(int(r["passed"]) for r in trials)
            for r in trials:
                # The walker alone drives the opening walk, so paired starts must agree there.
                self.assertEqual(r["walk_mps"], first_walk.setdefault(r["id"], r["walk_mps"]))
                self.assertLess(float(r["worst_excess_Nm"]), .02)
                good = (r["upright"] == "1" and float(r["walk_mps"]) > .40 and float(r["run_mps"]) > 3.85
                        and float(r["after_mps"]) > .40 and float(r["flight"]) > .095 and float(r["peak_side_m"]) < .61
                        and int(r["restarted_steps"]) >= 2 and float(r["pause_m"]) < .15
                        and float(r["still_mps"]) < .14 and float(r["boots"]) > .75)
                self.assertEqual(int(r["passed"]), int(good))
        self.assertEqual({"parent": 0, "brake": 48, "brake-112": 47}, passed)

    def test_stopping(self):
        import json
        reports = json.loads((ROOT/"results/stopping.json").read_text(encoding="utf8"))
        shared = json.loads((ROOT/"results/transition.json").read_text(encoding="utf8"))[1]
        self.assertEqual(["gentle","alone","alone-body","braker","braker-hard"], [r["group"] for r in reports])
        self.assertEqual([.9, 6., 6., 6., 8.], [r["brake"] for r in reports])
        self.assertEqual(["request","request","body","body","body"], [r["handoff"] for r in reports])
        self.assertEqual([None, None, None], [r["stop_sha256"] for r in reports[:3]])
        self.assertTrue(reports[3]["stop_sha256"] and reports[3]["stop_sha256"] == reports[4]["stop_sha256"])
        for report in reports:
            # Same 48 starts, walking network and sprint network as the transition test.
            for key in ("seed", "starts_sha256", "walk_sha256", "run_sha256"):
                self.assertEqual(shared[key], report[key])
        data = rows("stopping")
        self.assertEqual(240, len(data))
        passed, upright, first_walk, first_run = {}, {}, {}, {}
        for report in reports:
            trials = [r for r in data if r["group"] == report["group"]]
            self.assertEqual(list(range(48)), [int(r["id"]) for r in trials])
            self.assertEqual(report["actions_verified"], 48*21*round(30*report["seconds"]))
            self.assertEqual(report["physics_steps_verified"], 48*4*round(30*report["seconds"]))
            passed[report["group"]] = sum(int(r["passed"]) for r in trials)
            upright[report["group"]] = sum(int(r["upright"]) for r in trials)
            for r in trials:
                self.assertEqual((str(report["brake"]), report["handoff"]), (str(float(r["brake"])), r["handoff"]))
                # The braking network only takes over once the request falls, so the walk and sprint match across groups.
                self.assertEqual(r["walk_mps"], first_walk.setdefault(r["id"], r["walk_mps"]))
                self.assertEqual(r["run_mps"], first_run.setdefault(r["id"], r["run_mps"]))
                self.assertLess(float(r["worst_excess_Nm"]), .02)
                good = (r["upright"] == "1" and float(r["walk_mps"]) > .40 and float(r["run_mps"]) > 3.85
                        and float(r["after_mps"]) > .40 and float(r["flight"]) > .095 and float(r["peak_side_m"]) < .61
                        and int(r["restarted_steps"]) >= 2 and float(r["pause_m"]) < .15
                        and float(r["still_mps"]) < .14 and float(r["boots"]) > .75)
                self.assertEqual(int(r["passed"]), int(good))
                slowing = [r[k] for k in ("entry_mps", "slow_s", "slow_m", "decel_mps2")]
                # Time and distance to slow exist only for trials that stayed up.
                self.assertEqual([r["upright"] == "1"]*4, [bool(x) for x in slowing])
                if r["upright"] == "1":
                    self.assertAlmostEqual(float(r["decel_mps2"]), (float(r["entry_mps"])-1.)/float(r["slow_s"]), delta=1e-4)
        self.assertEqual({"gentle": 48, "alone": 0, "alone-body": 19, "braker": 47, "braker-hard": 45}, passed)
        self.assertEqual({"gentle": 48, "alone": 0, "alone-body": 24, "braker": 48, "braker-hard": 45}, upright)
        slow = lambda g, k: mean(float(r[k]) for r in data if r["group"] == g and r[k])
        self.assertLess(slow("braker", "slow_s"), .3*slow("gentle", "slow_s"))
        self.assertLess(slow("braker", "slow_m"), .3*slow("gentle", "slow_m"))

    def test_backflip(self):
        import json
        reports = json.loads((ROOT/"results/backflip.json").read_text(encoding="utf8"))
        data = rows("backflip")
        self.assertEqual(["base", "reward", "units", "hold", "robust", "turn", "catch"], [r["group"] for r in reports])
        self.assertEqual([19, 35, 36, 37, 38, 39, 40], [r["run"] for r in reports])
        self.assertEqual(49*len(reports), len(data))
        landed = {}
        for report in reports:
            # Every network flips from the same 48 varied starts and one unvaried start, on the same body and solver.
            self.assertEqual([583417, 48, 1., "landing", 30, 120, 224, 22, 121], [report[k] for k in
                "seed starts variation geometry decision_hz physics_hz iterations corrections decisions".split()])
            self.assertEqual((reports[0]["base_policy"], reports[0]["base_sha256"]), (report["base_policy"], report["base_sha256"]))
            self.assertEqual(report["weights"], 7*(12+report["landing_units"]+report["turn_units"]+8+report["catch_gains"]))
            self.assertEqual(report["solver_steps_verified"], 49*4*report["decisions"])
            trials = [r for r in data if r["group"] == report["group"]]
            self.assertEqual(list(range(49)), [int(r["id"]) for r in trials])
            tally = dict.fromkeys(("certified", "clean_bilateral", "one_flight", "planted_landing", "body_hits"), 0)
            for r in trials:
                f = lambda key: float(r[key])
                self.assertLess(f("worst_excess_Nm"), .02)
                certified = r["certified"] == "1"
                if certified:
                    # The baseline: 0.3 s or more in the air, the turn, a quiet upright finish and nothing but boots on the floor.
                    self.assertEqual("0", r["contact_elsewhere"])
                    self.assertGreaterEqual(round(120*f("flight_seconds")), 36)
                    self.assertTrue(f("rotation_air_deg") > 267. and f("landing_angle") > 312. and 341. < f("final_rotation_deg") < 379.)
                    self.assertTrue(f("min_chest_up") < -.85 and f("settled_seconds") >= .5 and f("peak_gap_mm") < 21.)
                # The stricter rules, recomputed from the exported measurements.
                bilateral = (certified and r["both_feet_within_75ms"] == "1" and f("other_air_seconds_before") < .05
                             and f("whole_body_turn_deg") > 255.)
                single = (bilateral and f("longest_second_flight_s") < .05 and f("max_height_before_m") < .025
                          and r["first_support_s"] != "" and f("first_support_s") < .05)
                planted = single and r["soles_ok"] == "1"
                self.assertEqual([int(bilateral), int(single), int(planted)], [int(r[k]) for k in ("clean_bilateral", "one_flight", "planted_landing")])
                if int(r["id"]):
                    for key in tally:
                        tally[key] += int(r[key]) if key != "body_hits" else int(r["contact_elsewhere"]) > 0
            self.assertEqual(tally, {key: report[key] for key in tally})
            landed[report["group"]] = (tally["certified"], tally["planted_landing"], tally["body_hits"])
        # Certified, planted and trials with another body part on the floor, of 48.
        self.assertEqual({"base": (1, 0, 47), "reward": (0, 0, 48), "units": (25, 19, 23), "hold": (43, 38, 5),
                          "robust": (45, 42, 3), "turn": (44, 44, 4), "catch": (48, 48, 0)}, landed)
        final = [r for r in data if r["group"] == "catch"]
        # The chosen network also lands the unvaried start, and every landing is held to the end of the trial.
        self.assertEqual(49, sum(int(r["planted_landing"]) for r in final))
        self.assertGreater(min(float(r["settled_seconds"]) for r in final), 2.4)

    def test_course(self):
        import json
        reports = json.loads((ROOT/"results/course.json").read_text(encoding="utf8"))
        self.assertEqual(["new", "before", "hard"], [r["group"] for r in reports])
        self.assertEqual([3., 3., 8.], [r["plan"]["drop"] for r in reports])
        self.assertEqual({604187}, {r["seed"] for r in reports})
        self.assertEqual(1, len({r["starts_sha256"] for r in reports}))
        for key in ("start", "walk", "run", "ease"):
            self.assertEqual(1, len({r["sha256"][key] for r in reports}))
        # Only the braking network behind the start differs in the first control, and only the request in the second.
        self.assertEqual(reports[0]["sha256"]["stop"], reports[2]["sha256"]["stop"])
        self.assertNotEqual(reports[0]["sha256"]["stop"], reports[1]["sha256"]["stop"])
        self.assertEqual(reports[1]["sha256"]["stop"], reports[1]["sha256"]["ease"])
        for other in reports[1:]:
            self.assertEqual({k: v for k, v in reports[0]["plan"].items() if k != "drop"},
                             {k: v for k, v in other["plan"].items() if k != "drop"})
        data = rows("course")
        self.assertEqual(144, len(data))
        stations = ("clean", "start", "sprint", "box", "finish", "lane", "fell")
        counts, opening = {}, {}
        for report in reports:
            trials = [r for r in data if r["group"] == report["group"]]
            self.assertEqual(list(range(48)), [int(r["id"]) for r in trials])
            self.assertEqual((30, 120, 224, 22, 12), tuple(report[k] for k in ("decision_hz", "physics_hz", "iterations", "corrections", "batch")))
            self.assertEqual(report["commands_verified"], 21*report["decisions_verified"])
            self.assertEqual(report["solver_steps_verified"], 4*(report["decisions_verified"]+48*report["hold_decisions"]))
            counts[report["group"]] = tuple(sum(int(r[k]) for r in trials) for k in stations)
            self.assertEqual(counts[report["group"]], tuple(report[k] for k in stations))
            low, high = report["box_m"]
            for r in trials:
                # Until the brake point every group runs the same start network from the same start.
                first = (r["side"], r["release_ms"], r["first_second_m"])
                self.assertEqual(first, opening.setdefault(r["id"], first))
                self.assertLess(float(r["worst_excess_Nm"]), .02)
                self.assertEqual(int(r["clean"]), int(all(int(r[k]) for k in stations[1:6])))
                self.assertEqual(int(r["lane"]), int(float(r["line_side_m"]) <= report["lane_half_m"]))
                self.assertEqual(r["fell"] == "1", bool(r["fall_stage"]))
                if r["sprint"] == "1":
                    self.assertTrue(float(r["peak_mps"]) >= report["sprint_mps"] and float(r["brake_at_m"]) <= low)
                if r["box"] == "1":
                    # The centre of mass and both ends of both soles stay inside the box for the still second.
                    self.assertTrue(low <= float(r["heel_m"]) <= float(r["stop_at_m"]) <= float(r["toe_m"]) <= high)
                if r["finish"] == "1":
                    self.assertTrue(r["fell"] == "0" and float(r["end_m"]) >= report["line_m"] and abs(float(r["end_yaw_deg"])) <= 20.)
                    self.assertGreater(float(r["total_s"]), float(r["finish_s"]))
                if r["slow_s"]:
                    self.assertAlmostEqual(float(r["slow_mps2"]), (float(r["entry_mps"])-1.)/float(r["slow_s"]), delta=1e-4)
        # Clean, start, sprint, stop box, finish, lane and falls, of 48.
        self.assertEqual({"new": (46, 48, 48, 48, 47, 46, 1), "before": (0, 48, 48, 0, 0, 38, 48),
                          "hard": (36, 48, 48, 44, 43, 38, 5)}, counts)
        self.assertEqual([{"ease": 1}, {"brake": 48}, {"halt": 4, "walk": 1}], [r["falls_by_stage"] for r in reports])
        new = [r for r in data if r["group"] == "new"]
        self.assertGreater(min(float(r["peak_mps"]) for r in new), 5.6)
        self.assertLess(max(float(r["slow_s"]) for r in new), 2.4)

    def test_vault(self):
        import json
        reports = json.loads((ROOT/"results/vault.json").read_text(encoding="utf8"))
        self.assertEqual(["new", "narrow", "blind", "before"], [r["group"] for r in reports])
        self.assertEqual({815263}, {r["seed"] for r in reports})
        self.assertEqual(1, len({r["starts_sha256"] for r in reports}))
        for key in ("start", "walk", "run", "stop", "ease"):
            self.assertEqual(1, len({r["sha256"][key] for r in reports}))
        new, narrow, blind, before = reports
        # The blind and before controls change the flip alone. The narrow control changes both jumps and the flip.
        for other in (blind, before):
            self.assertEqual((new["sha256"]["trench"], new["sha256"]["mount"]), (other["sha256"]["trench"], other["sha256"]["mount"]))
        self.assertEqual(4, len({r["sha256"]["flip"] for r in reports}))
        self.assertNotEqual(new["sha256"]["trench"], narrow["sha256"]["trench"])
        self.assertNotEqual(new["sha256"]["mount"], narrow["sha256"]["mount"])
        self.assertEqual(1, len({json.dumps(r["plan"], sort_keys=True) for r in reports}))
        data = rows("vault")
        self.assertEqual(192, len(data))
        stations = ("clean", "start", "sprint", "box", "line", "lane", "gap", "mount", "flip", "fell")
        counts, opening, jumps = {}, {}, {}
        for report in reports:
            trials = [r for r in data if r["group"] == report["group"]]
            self.assertEqual(list(range(48)), [int(r["id"]) for r in trials])
            self.assertEqual((30, 120, 224, 22, 12, "arena"), tuple(report[k] for k in ("decision_hz", "physics_hz", "iterations", "corrections", "batch", "geometry")))
            self.assertEqual(report["commands_verified"], 21*report["decisions_verified"])
            self.assertEqual(report["solver_steps_verified"], 4*(report["decisions_verified"]+48*report["hold_decisions"]))
            counts[report["group"]] = tuple(sum(int(r[k]) for r in trials) for k in stations)
            self.assertEqual(counts[report["group"]], tuple(report[k] for k in stations))
            for r in trials:
                # Until the trench every group runs the same networks from the same start.
                first = tuple(r[k] for k in ("side", "release_ms", "first_second_m", "start", "sprint", "box", "line", "stop_at_m", "line_s"))
                self.assertEqual(first, opening.setdefault(r["id"], first))
                if report["group"] != "narrow":
                    # Until the flip the three groups with the same jumps are one trial.
                    both = tuple(r[k] for k in ("gap", "mount", "gap_clear_m", "mount_heel_m", "mount_rest_s"))
                    self.assertEqual(both, jumps.setdefault(r["id"], both))
                self.assertLess(float(r["worst_excess_Nm"]), .02)
                self.assertEqual(r["fell"] == "1", bool(r["fall_stage"]))
                self.assertEqual(int(r["clean"]), int(all(int(r[k]) for k in stations[1:9]) and r["fell"] == "0" and float(r["joint_mm"]) < 21.))
                self.assertEqual(int(r["lane"]), int(float(r["side_m"]) <= report["lane_half_m"]))
                if r["gap"] == "1":
                    self.assertTrue(float(r["gap_toe_m"]) >= 0. and float(r["gap_clear_m"]) >= 0.)
                if r["mount"] == "1":
                    self.assertTrue(float(r["mount_heel_m"]) >= 0. and float(r["mount_toe_m"]) >= 0.)
                if r["flip"] == "1":
                    self.assertGreater(float(r["flip_turn_deg"]), 267.)
                    self.assertGreater(float(r["flip_landing_deg"]), 312.)
                    self.assertTrue(341. < float(r["flip_final_deg"]) < 379.)
                    self.assertLess(float(r["flip_chest_up"]), -.85)
                    self.assertGreaterEqual(float(r["flip_clear_m"]), 0.)
                    self.assertGreaterEqual(float(r["flip_air_s"]), .3)
                    self.assertLess(float(r["flip_gap_mm"]), 21.)
        # Clean, start, sprint, stop box, line, lane, gap, box, flip and falls, of 48.
        self.assertEqual({"new": (41, 48, 48, 47, 47, 46, 43, 43, 42, 6), "narrow": (34, 48, 48, 47, 47, 44, 41, 40, 35, 13),
                          "blind": (14, 48, 48, 47, 47, 46, 43, 43, 15, 33), "before": (0, 48, 48, 47, 47, 45, 43, 43, 0, 46)}, counts)
        self.assertEqual([{"flip": 1, "leap": 4, "brake": 1}, {"leap": 5, "flip": 4, "mount": 2, "brake": 1, "edge": 1},
                          {"flip": 28, "leap": 4, "brake": 1}, {"flip": 41, "leap": 4, "brake": 1}], [r["falls_by_stage"] for r in reports])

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
