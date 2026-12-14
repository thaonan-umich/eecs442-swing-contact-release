"""Hmr2 3d"""

import csv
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
BATCH = 32


def main(split_dir: Path, out: Path, hmr_root: Path):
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
    out = out.resolve()
    split_dir = split_dir.resolve()
    sys.path.insert(0, str(hmr_root))
    os.chdir(hmr_root)
    from hmr2.models import load_hmr2
    from hmr2.datasets.vitdet_dataset import ViTDetDataset
    from hmr2.utils import recursive_to

    model, cfg = load_hmr2()
    model = model.to("cuda").eval()
    n = len(samples)
    j3 = np.full((n, 5, 25, 3), np.nan, np.float32)
    k2 = np.full((n, 5, 25, 2), np.nan, np.float32)
    valid = np.zeros((n, 5), bool)
    jobs = [
        (i, j, split_dir / s["frames_dir"] / f"{nm}.jpg", boxes[s["sample_id"], nm])
        for i, s in enumerate(samples)
        for j, nm in enumerate(NAMES)
    ]
    jobs = [job for job in jobs if job[3] is not None]
    print(
        f"{split_dir}: {n} samples, {len(jobs)} / {n * 5} frames with boxes, GPU {torch.cuda.get_device_name(0)}",
        flush=True,
    )
    t0 = time.time()
    for b in range(0, len(jobs), BATCH):
        batch = jobs[b : b + BATCH]
        items = []
        for _, _, path, box in batch:
            image = cv2.imread(str(path))
            if image is None:
                raise FileNotFoundError(path)
            items.append(ViTDetDataset(cfg, image, np.asarray([box], np.float32))[0])
        x = recursive_to(default_collate(items), "cuda")
        with torch.inference_mode():
            o = model(x)
        joints = o["pred_keypoints_3d"][:, :25].float().cpu().numpy()
        crop = o["pred_keypoints_2d"][:, :25].float().cpu().numpy()
        size = x["box_size"].float().cpu().numpy()[:, None, None]
        center = x["box_center"].float().cpu().numpy()[:, None, :]
        pixels = crop * size + center
        if not (np.isfinite(joints).all() and np.isfinite(pixels).all()):
            raise ValueError(f"batch {b} contains nonfinite values")
        for k, (i, j, _, _) in enumerate(batch):
            j3[i, j], k2[i, j], valid[i, j] = (joints[k], pixels[k], True)
        if b // BATCH % 50 == 0:
            print(
                f"  {min(b + BATCH, len(jobs))}/{len(jobs)} frame, {time.time() - t0:.0f} s",
                flush=True,
            )
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        joints_3d=j3,
        keypoints_2d=k2,
        valid=valid,
        sample_ids=np.array([s["sample_id"] for s in samples]),
        labels=np.array([int(s["label"]) for s in samples]),
        views=np.array([s["view"] for s in samples]),
        video_groups=np.array(
            [f"{s['batch']}/{s['package']}/{s['video']}" for s in samples]
        ),
        frame_names=np.array(NAMES),
    )
    print(
        f"Done: {valid.sum()} valid poses, {(~valid).sum()} missing boxes, elapsed {time.time() - t0:.0f} s → {out}"
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]).expanduser())
