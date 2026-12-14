"""Bench pose 3d"""

import csv
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
import cv2
import numpy as np
import torch
from torch.utils.data import default_collate

NAMES = ("m2", "m1", "c", "p1", "p2")
N, WARM = (100, 10)


def main(split_dir: Path, out: Path, hmr_root: Path):
    split_dir, out = (split_dir.resolve(), out.resolve())
    with open(split_dir / "samples.csv", newline="", encoding="utf-8-sig") as f:
        samples = list(csv.DictReader(f))
    boxes = {}
    with open(
        split_dir / "detections" / "boxes.csv", newline="", encoding="utf-8"
    ) as f:
        for r in csv.DictReader(f):
            boxes[r["sample_id"], r["frame"]] = (
                None
                if r["x1"] == ""
                else [float(r[k]) for k in ("x1", "y1", "x2", "y2")]
            )
    cands = [
        s for s in samples if all((boxes[s["sample_id"], n] is not None for n in NAMES))
    ][: N + WARM]
    imgs = [
        [cv2.imread(str(split_dir / s["frames_dir"] / f"{n}.jpg")) for n in NAMES]
        for s in cands
    ]
    bx = [[boxes[s["sample_id"], n] for n in NAMES] for s in cands]
    sys.path.insert(0, str(hmr_root))
    os.chdir(hmr_root)
    from hmr2.models import load_hmr2
    from hmr2.datasets.vitdet_dataset import ViTDetDataset
    from hmr2.utils import recursive_to

    model, cfg = load_hmr2()
    model = model.to("cuda").eval()

    def run(i, frames):
        items = [
            ViTDetDataset(cfg, imgs[i][j], np.asarray([bx[i][j]], np.float32))[0]
            for j in frames
        ]
        with torch.inference_mode():
            model(recursive_to(default_collate(items), "cuda"))
        torch.cuda.synchronize()

    res = {}
    for name, frames in (("single", [2]), ("multi", range(5))):
        for i in range(WARM):
            run(i, frames)
        t = time.perf_counter()
        for i in range(WARM, WARM + N):
            run(i, frames)
        res[name] = (time.perf_counter() - t) / N
        print(f"3D {name}: {res[name] * 1000:.1f} ms / candidate", flush=True)
    out.write_text(json.dumps(res), encoding="utf-8")
    print(f"→ {out}")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]).expanduser())
