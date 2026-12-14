"""Reconstruct Table 1 from fold-level metrics and recorded benchmark times."""

import json, sys
from pathlib import Path
from statistics import mean, pstdev

base = Path(__file__).resolve().parent / "results"
runs = json.loads(
    (Path(sys.argv[1]) if len(sys.argv) > 1 else base / "runs.json").read_text()
)["runs"]
ms = json.loads((base / "cost_ms.json").read_text())
heads = {
    "single": "Single frame",
    "meanpool": "Mean Pooling",
    "bigru": "Bi-GRU",
    "tcn": "Temporal CNN",
}
assert len(runs) == 120
print("| Pose | Head | P | R | F1 ± SD | Rej@95 | Cost |")
print("|---|---|---:|---:|---:|---:|---:|")
for k in ("2d", "3d"):
    for m, name in heads.items():
        rows = [v for v in runs if v["kind"] == k and v["model"] == m]
        assert {(v["fold"], v["seed"]) for v in rows} == {
            (i, j) for i in range(1, 6) for j in range(3)
        }

        def folds(key):
            return [mean(v[key] for v in rows if v["fold"] == i) for i in range(1, 6)]

        p, r, f, rej = map(folds, ("p", "r", "f1", "ex95"))
        cost = ms[k + "/" + m]["relative"]
        print(
            f"| {k.upper()} | {name} | {mean(p):.3f} | {mean(r):.3f} | {mean(f):.3f} ± {pstdev(f):.3f} | {mean(rej):.0%} | {cost:.1f}× |"
        )
