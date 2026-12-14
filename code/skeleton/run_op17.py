"""Five-fold training and evaluation of all eight configurations."""

import csv
import json
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import average_precision_score
import preprocess as P
from task_c_temporal_models import BiGRUTemporal, SingleFrameMeanPooling, TemporalCNN

ROOT = Path(__file__).resolve().parents[2]
POSE = ROOT / "data" / "pose_v1"
KINDS = {"2d": "keypoints", "3d": "joints_3d"}
MODELS = ("single", "bigru", "tcn", "meanpool")
NAMES = {
    "single": "Single-frame MLP",
    "bigru": "Bi-GRU",
    "tcn": "Temporal CNN",
    "meanpool": "Mean Pooling",
}
SEEDS = (0, 1, 2)
RS = (0.7, 0.8, 0.9, 0.95, 0.98)
EPOCHS, LR, WD, BS, H = (40, 0.001, 0.01, 128, 64)
DEV = "cuda" if torch.cuda.is_available() else "cpu"


class Net(torch.nn.Module):
    def __init__(self, model, D):
        super().__init__()
        self.model = model
        if model == "single":
            self.body = torch.nn.Sequential(
                torch.nn.Linear(D, H), torch.nn.GELU(), torch.nn.Dropout(0.1)
            )
        else:
            self.body = {
                "bigru": BiGRUTemporal,
                "tcn": TemporalCNN,
                "meanpool": SingleFrameMeanPooling,
            }[model](D, H, 0.1)
        self.head = torch.nn.Linear(H, 1)

    def forward(self, x):
        if self.model == "single":
            z = self.body(x[:, 2])
        elif self.model == "meanpool":
            z = self.body(x)
        else:
            z = self.body(x)[:, 2]
        return self.head(z).squeeze(-1)


def load(kind):
    X, y, vid, ids = ([], [], [], [])
    for s in ("train", "val"):
        d = dict(np.load(POSE / kind / f"{s}.npz"))
        f, keep, _ = P.preprocess_all(d[KINDS[kind]], d["valid"], kind)
        X.append(f)
        y.append(d["labels"][keep])
        ids.append(d["sample_ids"][keep])
        vid.append(
            np.array(["/".join(g.split("/")[:2]) for g in d["video_groups"][keep]])
        )
    return (
        np.concatenate(X),
        np.concatenate(y),
        np.concatenate(vid),
        np.concatenate(ids),
    )


def exclusion(s, y, r):
    pos = np.sort(s[y == 1])
    thr = pos[int(np.floor((1 - r) * len(pos)))]
    return float((s[y == 0] < thr).mean())


def metrics(s, y):
    pred = s > 0
    tp = int((pred & (y == 1)).sum())
    p = tp / max(int(pred.sum()), 1)
    r = tp / max(int((y == 1).sum()), 1)
    return dict(
        f1=2 * p * r / max(p + r, 1e-09),
        p=p,
        r=r,
        prauc=float(average_precision_score(y, s)),
        **{f"ex{int(q * 100)}": exclusion(s, y, q) for q in RS},
    )


def train_eval(model, Xtr, ytr, Xva, yva, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    net = Net(model, Xtr.shape[-1]).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=WD)
    lossf = torch.nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor((ytr == 0).sum() / (ytr == 1).sum(), device=DEV)
    )
    xt, yt = (
        torch.tensor(Xtr, device=DEV),
        torch.tensor(ytr, dtype=torch.float32, device=DEV),
    )
    for _ in range(EPOCHS):
        net.train()
        for b in torch.randperm(len(xt), device=DEV).split(BS):
            loss = lossf(net(xt[b]), yt[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
    net.eval()
    with torch.inference_mode():
        s = net(torch.tensor(Xva, device=DEV)).cpu().numpy()
    return (metrics(s, yva), net)


def main():
    with open(
        ROOT / "data/annotations/split_5fold.csv", newline="", encoding="utf-8-sig"
    ) as f:
        fold_of = {
            f"{r['batch']}/{r['package']}": int(r["fold"]) for r in csv.DictReader(f)
        }
    runs = []
    for kind in KINDS:
        X, y, vid, _ = load(kind)
        fold = np.array([fold_of[v] for v in vid])
        print(
            f"{kind}: {len(y)} samples, D = {X.shape[-1]}, samples per fold {np.bincount(fold)[1:].tolist()}",
            flush=True,
        )
        for model in MODELS:
            for k in range(1, 6):
                tr, va = (fold != k, fold == k)
                for seed in SEEDS:
                    m, net = train_eval(model, X[tr], y[tr], X[va], y[va], seed)
                    runs.append(dict(kind=kind, model=model, fold=k, seed=seed, **m))
            print(kind, model, "finished")
            torch.save(net.state_dict(), POSE / f"{kind}-{model}-fold5-seed2.pt")
    (POSE / "cv.json").write_text(json.dumps({"runs": runs}, indent=1))


if __name__ == "__main__":
    main()
