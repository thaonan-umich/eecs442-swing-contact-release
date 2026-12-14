"""Bench cost"""

import csv
import json
import time
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from transformers import VitPoseForPoseEstimation, VitPoseImageProcessor
import preprocess as P
from run_op17 import MODELS, NAMES, Net
from vitpose_2d import MODEL_ID, MODEL_REVISION

ROOT = Path(__file__).resolve().parents[2]
SPLIT = ROOT / "data/samples/val"
FRAMES = ("m2", "m1", "c", "p1", "p2")
N, WARM = (100, 10)
DEV = "cuda"


def sync():
    torch.cuda.synchronize()


def bench_2d():
    with open(SPLIT / "samples.csv", newline="", encoding="utf-8-sig") as f:
        samples = list(csv.DictReader(f))
    boxes = {}
    with open(SPLIT / "detections" / "boxes.csv", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            boxes[r["sample_id"], r["frame"]] = (
                None
                if r["x1"] == ""
                else [float(r[k]) for k in ("x1", "y1", "x2", "y2")]
            )
    cands = [
        s
        for s in samples
        if all((boxes[s["sample_id"], n] is not None for n in FRAMES))
    ][: N + WARM]
    imgs = [
        [
            Image.open(SPLIT / s["frames_dir"] / f"{n}.jpg").convert("RGB")
            for n in FRAMES
        ]
        for s in cands
    ]
    bx = [
        [
            [x1, y1, x2 - x1, y2 - y1]
            for x1, y1, x2, y2 in (boxes[s["sample_id"], n] for n in FRAMES)
        ]
        for s in cands
    ]
    proc = VitPoseImageProcessor.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
    model = (
        VitPoseForPoseEstimation.from_pretrained(
            MODEL_ID, revision=MODEL_REVISION, use_safetensors=True
        )
        .to(DEV)
        .eval()
    )

    def run(i, frames):
        b = [[bx[i][j]] for j in frames]
        inputs = proc(
            images=[imgs[i][j] for j in frames], boxes=b, return_tensors="pt"
        ).to(DEV)
        with torch.inference_mode():
            o = model(**inputs)
        o.heatmaps = o.heatmaps.float().cpu()
        proc.post_process_pose_estimation(o, boxes=b, threshold=None)
        sync()

    res = {}
    for name, frames in (("single", [2]), ("multi", list(range(5)))):
        for i in range(WARM):
            run(i, frames)
        t = time.perf_counter()
        for i in range(WARM, WARM + N):
            run(i, frames)
        res[name] = (time.perf_counter() - t) / N
        print(f"2D {name}: {res[name] * 1000:.1f} ms / candidate", flush=True)
    return res


def bench_rest(kind):
    d = dict(np.load(ROOT / "data/pose_v1" / kind / "val.npz"))
    key = "keypoints" if kind == "2d" else "joints_3d"
    idx = np.flatnonzero(d["valid"].all(1))[: N + WARM]
    t = time.perf_counter()
    for i in idx:
        P.preprocess_sample(d[key][i], d["valid"][i], kind)
    pre = (time.perf_counter() - t) / len(idx)
    D = 48 if kind == "2d" else 72
    out = {}
    for m in MODELS:
        net = Net(m, D).to(DEV).eval()
        x = torch.randn(1, 5, D, device=DEV)
        with torch.inference_mode():
            for _ in range(WARM):
                net(x)
            sync()
            t = time.perf_counter()
            for _ in range(N):
                net(x)
            sync()
        out[m] = dict(pre=pre, clf=(time.perf_counter() - t) / N)
    return out


def main():
    pose = {
        "2d": bench_2d(),
        "3d": json.loads(
            (ROOT / "data/pose_v1/bench_3d.json").read_text(encoding="utf-8")
        ),
    }
    rows = []
    for kind in ("2d", "3d"):
        rest = bench_rest(kind)
        for m in MODELS:
            p = pose[kind]["single" if m == "single" else "multi"]
            rows.append(
                (f"{kind.upper()} {NAMES[m]}", p, rest[m]["pre"], rest[m]["clf"])
            )
    base = min((p + a + b for _, p, a, b in rows))
    lines = [
        "| Model | Pose | Preprocessing | Classifier | Total | **Relative time** |",
        "|---|---|---|---|---|---|",
    ]
    for name, p, a, b in sorted(rows, key=lambda r: r[1] + r[2] + r[3]):
        tot = p + a + b
        lines.append(
            f"| {name} | {p * 1000:.1f} ms | {a * 1000:.2f} ms | {b * 1000:.2f} ms | {tot * 1000:.1f} ms | **{tot / base:.1f}×** |"
        )
    out = ROOT / "data/pose_v1/op17_cost.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"→ {out}")


if __name__ == "__main__":
    main()
