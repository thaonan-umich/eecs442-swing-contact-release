"""Encode candidate-centered pose sequences."""

import numpy as np

JOINTS = (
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
COCO17_IDX = (5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16)
BODY25_IDX = (5, 2, 6, 3, 7, 4, 12, 9, 13, 10, 14, 11)
LSH, RSH, LHIP, RHIP = (0, 1, 6, 7)
BONES = (
    (0, 2),
    (2, 4),
    (1, 3),
    (3, 5),
    (6, 8),
    (8, 10),
    (7, 9),
    (9, 11),
    (0, 1),
    (6, 7),
    (0, 6),
    (1, 7),
)
BONE_NAMES = (
    "L_upper_arm",
    "L_forearm",
    "R_upper_arm",
    "R_forearm",
    "L_thigh",
    "L_shin",
    "R_thigh",
    "R_shin",
    "shoulders",
    "hips",
    "L_torso",
    "R_torso",
)
CENTER = 2
EPS = 1e-06


def select_joints(raw: np.ndarray, kind: str) -> np.ndarray:
    if kind == "2d":
        x = raw[..., COCO17_IDX, :].astype(np.float64)
        x[..., 1] *= -1
        return x
    return raw[..., BODY25_IDX, :].astype(np.float64)


def fill_missing(seq: np.ndarray, valid: np.ndarray):
    out = seq.copy()
    ok = np.flatnonzero(valid)
    for t in np.flatnonzero(~valid):
        d = np.abs(ok - t) * 10 + np.abs(ok - CENTER)
        out[t] = seq[ok[np.argmin(d)]]
    return (out, int((~valid).sum()))


def body_frame(c: np.ndarray, kind: str):
    hip = (c[LHIP] + c[RHIP]) / 2
    sh = (c[LSH] + c[RSH]) / 2
    scale = np.linalg.norm(sh - hip)
    if kind == "2d":
        return (hip, scale, np.eye(2))
    x = c[RHIP] - c[LHIP]
    x = x / (np.linalg.norm(x) + EPS)
    y = sh - hip
    y = y - y @ x * x
    y = y / (np.linalg.norm(y) + EPS)
    return (hip, scale, np.stack([x, y, np.cross(x, y)]))


def normalize(seq: np.ndarray, kind: str) -> np.ndarray:
    hip, scale, R = body_frame(seq[CENTER], kind)
    return (seq - hip) @ R.T / scale


def bone_vectors(norm: np.ndarray) -> np.ndarray:
    v = np.stack([norm[:, b] - norm[:, a] for a, b in BONES], axis=1)
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + EPS)


def features(norm: np.ndarray) -> np.ndarray:
    return np.concatenate(
        [norm.reshape(len(norm), -1), bone_vectors(norm).reshape(len(norm), -1)], axis=1
    )


def preprocess_sample(raw: np.ndarray, valid: np.ndarray, kind: str):
    if not valid[CENTER]:
        return (None, 0)
    seq, n_fill = fill_missing(select_joints(raw, kind), valid)
    if not np.isfinite(seq).all():
        return (None, n_fill)
    _, scale, _ = body_frame(seq[CENTER], kind)
    if scale < EPS:
        return (None, n_fill)
    return (features(normalize(seq, kind)).astype(np.float32), n_fill)


def preprocess_all(raw: np.ndarray, valid: np.ndarray, kind: str):
    X, keep, fills = ([], [], [])
    for i in range(len(raw)):
        f, n = preprocess_sample(raw[i], valid[i], kind)
        if f is not None:
            X.append(f)
            keep.append(i)
            fills.append(n)
    return (np.stack(X), np.array(keep), np.array(fills))
