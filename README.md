# 2D or 3D, Single Frame or Temporal?
## Recognizing a Tennis Player's Ball-Contact Moments from Human Pose

Given an audio candidate, did the filmed player hit the ball? The classifier returns one probability at the supplied time. Missed swings can resemble contacts.

We compare [ViTPose](code/skeleton/vitpose_2d.py) and [HMR 2.0](code/skeleton/hmr2_3d.py) on the same 5,075 candidates from 81 videos. [Preprocessing](code/skeleton/preprocess.py) encodes 12 joints and 12 bone directions per frame. The [classifier](code/skeleton/run_op17.py) uses the center frame or [aggregates five frames](code/skeleton/task_c_temporal_models.py) spaced about 33 ms apart. A linear layer and sigmoid map 64 features to the contact probability.

### Rebuild Table 1

Run `python -X utf8 table.py` with Python 3.11. No downloads required. This aggregates 120 saved runs, averaging three seeds per fold before computing five-fold means and population SD. Relative times come from the separate GPU benchmark.

| Pose | Head | P | R | F1 ± SD | Rej@95 | Cost |
|---|---|---:|---:|---:|---:|---:|
| 2D | Single frame | 0.708 | 0.841 | 0.767 ± 0.028 | 69% | 1.0× |
| 2D | Mean Pooling | 0.705 | 0.859 | 0.773 ± 0.024 | 75% | 4.4× |
| 2D | Bi-GRU | 0.902 | 0.928 | 0.914 ± 0.008 | 94% | 4.4× |
| 2D | Temporal CNN | 0.919 | 0.935 | 0.927 ± 0.013 | 96% | 4.4× |
| 3D | Single frame | 0.782 | 0.900 | 0.836 ± 0.024 | 81% | 1.7× |
| 3D | Mean Pooling | 0.809 | 0.922 | 0.861 ± 0.023 | 89% | 8.1× |
| 3D | Bi-GRU | 0.952 | 0.965 | 0.958 ± 0.012 | 98% | 8.1× |
| 3D | Temporal CNN | 0.947 | 0.966 | 0.956 ± 0.012 | 99% | 8.1× |

The 2D temporal CNN retains 95% of positives while rejecting 96% of negatives at the recall operating point. F1 uses a separate fixed 0.5 threshold. The 3D pipeline changes both estimator and alignment.

### Run the models

From an activated Python 3.11 environment at the project root:

```sh
python -m pip install -r requirements.txt
python code/skeleton/infer.py
```

This CPU check exercises all eight models with synthetic poses and random weights. It does not measure accuracy. [Reproduction guide](REPRODUCE.md) covers extraction, training, evaluation, timing and inference. Private data and trained weights are excluded.
