# Reproducing the study

## Inputs

Full training requires authorized data and the original fold assignments. The project starts with audio candidates, labeled by humans, and preselected player boxes. Video decoding, audio detection and person detection are upstream. Do not redistribute private videos, pose archives or third-party weights. Follow each model provider's terms.

Prepare two storage shards under `data/samples/{train,val}`. Each contains:

- `samples.csv` with columns `sample_id,frames_dir,label,view,batch,package,video`. Use unique IDs and binary labels (1 for the filmed player's contact, 0 otherwise). View is side or back. Each batch/package pair identifies one video.
- A relative frames_dir per candidate with m2.jpg, m1.jpg, c.jpg, p1.jpg and p2.jpg at approximately −66, −33, 0, 33 and 66 ms. The center is the audio proposal.
- `detections/boxes.csv` with `sample_id,frame,x1,y1,x2,y2` per frame. Use frame stems and pixel corners. Leave coordinates blank for missing detections.
- Separately, `data/annotations/split_5fold.csv` contains batch,package,fold (one row per video, folds 1–5). Both shards are pooled before splitting. Never assign clips independently. New assignments change the experiment.

## Extract poses

Run from the release root. For 2D install the optional packages. For 3D use a separate CUDA environment with OpenCV, a configured [4D-Humans](https://github.com/shubham-goel/4D-Humans) checkout and authorized HMR 2.0 and SMPL assets. Set HMR_PYTHON to that interpreter and HMR_ROOT to the absolute checkout path. Bash example:

```bash
python -m pip install -r pose-requirements.txt
for s in train val; do
  python code/skeleton/vitpose_2d.py data/samples/$s data/pose_v1/2d/$s.npz
  "$HMR_PYTHON" code/skeleton/hmr2_3d.py data/samples/$s data/pose_v1/3d/$s.npz "$HMR_ROOT"
done
```

Alternatively provide those four NPZs directly. Each contains labels, sample_ids, video_groups (batch/package/video), valid (N,5 boolean), and keypoints (N,5,17,2 COCO) or joints_3d (N,5,25,3 BODY_25). Use numeric and Unicode arrays without pickling. Missing centers and degenerate torsos are excluded. Other missing frames use the nearest valid pose. The reference set has 5,075 usable candidates, including 1,405 positives.

## Train and evaluate

```bash
python code/skeleton/run_op17.py
python -X utf8 table.py data/pose_v1/cv.json
python code/skeleton/infer.py --kind 2d --model tcn --npz data/pose_v1/2d/val.npz --index 0 --weights data/pose_v1/2d-tcn-fold5-seed2.pt
```

Training runs 8 configurations × 5 video folds × seeds 0,1,2. AdamW uses lr 0.001, weight decay 0.01, 40 epochs and batches of 128. Positive BCE weight equals training negatives divided by positives. The last fold/seed checkpoint per model supports demonstration on a valid index. An arbitrary index may overlap training. Only held-out fold metrics measure generalization. Rej@95 uses the held-out positive score quantile and is descriptive, not a calibrated deployment threshold. Hardware and library differences may affect results.

## Time the pipeline

```bash
"$HMR_PYTHON" code/skeleton/bench_pose_3d.py data/samples/val data/pose_v1/bench_3d.json "$HMR_ROOT"
python code/skeleton/bench_cost.py
```

Use at least 110 complete validation candidates. The original benchmark used an RTX 4070 Laptop GPU with frames preloaded and person boxes supplied. Pose inference uses 10 warmups and 100 timed candidates per setting. See data/pose_v1/op17_cost.md for fresh timings. The table script always uses the recorded ratios from op17_cost.md in results/cost_ms.json. Recomputing ratios from rounded milliseconds can change the last decimal.
