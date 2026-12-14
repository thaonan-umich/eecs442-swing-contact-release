"""Vitpose 2d"""

import csv
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from transformers import VitPoseForPoseEstimation, VitPoseImageProcessor

MODEL_ID = "usyd-community/vitpose-base-simple"
MODEL_REVISION = "a93ac0c67e0b7e2c55287d21d4c460c8f3c54d45"
NAMES = ("m2", "m1", "c", "p1", "p2")
COCO17 = (
    "nose",
    "left_eye",
    "right_eye",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
)
BATCH = 32


def main(split_dir: Path, out: Path):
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
    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = VitPoseImageProcessor.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
    model = (
        VitPoseForPoseEstimation.from_pretrained(
            MODEL_ID, revision=MODEL_REVISION, use_safetensors=True
        )
        .to(device)
        .eval()
    )
    labels = tuple(
        (
            model.config.id2label[i]
            .lower()
            .replace("l_", "left_")
            .replace("r_", "right_")
            for i in range(17)
        )
    )
    if labels != COCO17:
        raise ValueError(f"unexpected order, expected COCO-17: {labels}")
    n = len(samples)
    kp = np.full((n, 5, 17, 2), np.nan, np.float32)
    sc = np.full((n, 5, 17), np.nan, np.float32)
    valid = np.zeros((n, 5), bool)
    jobs = [
        (i, j, split_dir / s["frames_dir"] / f"{nm}.jpg", boxes[s["sample_id"], nm])
        for i, s in enumerate(samples)
        for j, nm in enumerate(NAMES)
    ]
    jobs = [job for job in jobs if job[3] is not None]
    print(
        f"{split_dir}: {n} samples, {len(jobs)} / {n * 5} frames with boxes, device {device}",
        flush=True,
    )
    load = lambda job: Image.open(job[2]).convert("RGB")
    t0 = time.time()
    with ThreadPoolExecutor(8) as pool:
        batches = [jobs[k : k + BATCH] for k in range(0, len(jobs), BATCH)]
        nxt = pool.map(load, batches[0]) if batches else None
        for b, batch in enumerate(batches):
            images = list(nxt)
            if b + 1 < len(batches):
                nxt = pool.map(load, batches[b + 1])
            bx = [[[x1, y1, x2 - x1, y2 - y1]] for *_, (x1, y1, x2, y2) in batch]
            inputs = processor(images=images, boxes=bx, return_tensors="pt").to(device)
            with torch.inference_mode():
                out_ = model(**inputs)
            out_.heatmaps = out_.heatmaps.float().cpu()
            res = processor.post_process_pose_estimation(out_, boxes=bx, threshold=None)
            for (i, j, _, _), r in zip(batch, res):
                p = r[0]
                if p["labels"].tolist() != list(range(17)):
                    raise ValueError(
                        f"sample {samples[i]['sample_id']} frame {NAMES[j]} expected 17 joints"
                    )
                kp[i, j] = p["keypoints"].numpy()
                sc[i, j] = p["scores"].numpy()
                valid[i, j] = True
            if b % 100 == 0:
                print(
                    f"  {min((b + 1) * BATCH, len(jobs))}/{len(jobs)} frame, {time.time() - t0:.0f} s",
                    flush=True,
                )
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        keypoints=kp,
        scores=sc,
        valid=valid,
        sample_ids=np.array([s["sample_id"] for s in samples]),
        labels=np.array([int(s["label"]) for s in samples]),
        views=np.array([s["view"] for s in samples]),
        video_groups=np.array(
            [f"{s['batch']}/{s['package']}/{s['video']}" for s in samples]
        ),
        frame_names=np.array(NAMES),
        joint_names=np.array(COCO17),
        model=np.array(f"{MODEL_ID}@{MODEL_REVISION}"),
    )
    print(
        f"Done: {valid.sum()} valid poses, {(~valid).sum()} missing boxes, elapsed {time.time() - t0:.0f} s → {out}"
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
