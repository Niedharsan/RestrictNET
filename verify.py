"""Recalculate the pilot and held-out comparisons from archived outputs."""
from collections import defaultdict
import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent

def rows(path):
    with (ROOT / path).open(newline="") as src:
        return list(csv.DictReader(src))

def verify():
    by_run = defaultdict(dict)
    for row in rows("paired/pilot.csv"):
        key = (row["model"], row["seed"], row["group"])
        assert row["unit"] not in by_run[key] and row["both"] in ("0", "1")
        by_run[key][row["unit"]] = int(row["both"])
    recorded = {(r["model"], r["seed"], r["group"]): (int(r["sum"]), int(r["size"]))
                for r in rows("paired/pilot_by_run.csv")}
    assert {k: (sum(v.values()), len(v)) for k, v in by_run.items()} == recorded
    keys = [("LabOS GPT-6.3 Astra", ""), ("LabOS GPT-6.1 Sol", "")]
    keys.extend(("M2 + distance", str(i)) for i in (81923, 81924, 81925))
    for (model, seed), expected in zip(keys, [0, 0, 1, 3, 2]):
        key = model, seed, "Change"
        assert set(by_run[key]) == {"S005", "S052", "S101"}
        assert recorded[key] == (expected, 3)
        print(model, seed, f"{expected}/3")

    errors = defaultdict(dict)
    observed = {}
    for r in rows("efficiency/predictions.csv"):
        key = r["pool"], r["model"]
        i = r["context_id"]
        y = float(r["observed_log_ratio"])
        assert observed.setdefault((key[0], i), y) == y
        assert i not in errors[key]
        errors[key][i] = float(r["predicted_log_ratio"]) - y
    metrics = json.loads((ROOT / "efficiency/metrics.json").read_text())
    assert set(errors) == {(p, m) for p in metrics for m in metrics[p]["models"]}
    for (pool, model), data in errors.items():
        assert set(data) == {f"C{i:02}" for i in range(1, 28)}
        e = list(data.values())
        target = metrics[pool]["models"][model]
        assert math.isclose(math.sqrt(sum(x*x for x in e)/len(e)), target["rmse"], abs_tol=1e-10)
        assert math.isclose(sum(map(abs, e))/len(e), target["mae"], abs_tol=1e-10)
    models = metrics["limiting"]["models"]
    base, score = [models[m]["rmse"] for m in ("fixed_recognition_calibrated", "N1_conv")]
    print(f"{len(errors)} comparisons verified. RMSE {base:.3f} to {score:.3f}, {100*(1-score/base):.2f}% lower.")

if __name__ == "__main__":
    verify()
