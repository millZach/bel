"""Extract small, explicit columns from local simulation reports for publication."""
from pathlib import Path
import csv
import json

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    with (ROOT / path).open(encoding="utf8", newline="") as stream:
        return list(csv.DictReader(stream))


def save(name, records):
    out = ROOT / "results" / (name + ".csv")
    out.parent.mkdir(exist_ok=True)
    with out.open("w", newline="", encoding="utf8") as stream:
        w = csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(records)
    print(out.name, len(records))


def select(row, keys):
    return {key: row[key] for key in keys.split()}


def main():
    records = []
    for actor in ("baseline", "fly", "shuffle", "wide"):
        for impulse in (0, 18, 32, 65):
            for row in read(f"evaluation/{actor}/push-{impulse:02d}.csv"):
                keys = "id command success metres lateral steps other hit finish resets"
                records.append(dict(actor=actor, impulse_Ns=impulse, **select(row, keys)))
    save("balance", records)

    records = []
    for phase in ("before", "after"):
        for demand in ("demo", "turn", "stop", "straight"):
            for row in read(f"evaluation/command-{phase}/{demand}.csv"):
                keys = "id success upright yaw_mae_deg speed_mae requested_deg turn_deg halt_drift halt_speed resumed walk_m"
                records.append(dict(phase=phase, demand=demand, **select(row, keys)))
    save("steering", records)

    records = []
    path = "evaluation/stride-check/pace-518"
    for trial, gait in zip(read(path+".csv"), read(path+"-gait.csv"), strict=True):
        assert trial["id"] == gait["id"]
        row = select(trial, "id passed speed_mps mph peak_lateral_m air_share flights strides joint_error_mm nonboot_contacts motor_fraction")
        row.update(select(gait, "R_step_ms L_step_ms gap_step_ms gap_stance_ms gap_reach_cm gap_low_hip_cm"))
        records.append(row)
    save("sprint", records)

    records = []
    coverage = json.loads((ROOT/"media/archive/coverage.json").read_text())
    for entry in coverage["chapters"]:
        if entry["chapter"] > 17:
            break
        records.append(select(entry, "chapter run title source worlds frames attempts episodes decisions"))
    save("first-17", records)


if __name__ == "__main__":
    main()
