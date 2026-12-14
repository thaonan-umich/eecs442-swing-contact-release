"""Run one pose candidate or exercise every encoder with synthetic inputs."""

import argparse
import numpy as np
import torch
from run_op17 import KINDS, MODELS, Net, metrics
from preprocess import preprocess_sample


def predict(x, model, checkpoint=None):
    net = Net(model, x.shape[-1]).eval()
    if checkpoint:
        net.load_state_dict(
            torch.load(checkpoint, map_location="cpu", weights_only=True)
        )
    with torch.inference_mode():
        logits = net(torch.from_numpy(x[None]))
    assert logits.shape == (1,) and torch.isfinite(logits).all()
    return logits.sigmoid().item()


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--npz")
    cli.add_argument("--index", type=int, default=0)
    cli.add_argument("--kind", choices=KINDS, default="2d")
    cli.add_argument("--model", choices=MODELS, default="tcn")
    cli.add_argument("--weights")
    args = cli.parse_args()
    if args.npz and args.weights:
        with np.load(args.npz) as data:
            x, _ = preprocess_sample(
                data[KINDS[args.kind]][args.index], data["valid"][args.index], args.kind
            )
        if x is None:
            cli.error("Unusable center pose or invalid sequence")
        print("Hit probability", predict(x, args.model, args.weights))
    elif args.npz or args.weights:
        cli.error("Supply both --npz and --weights")
    else:
        print("Synthetic poses and random weights. Scores have no predictive meaning.")
        torch.manual_seed(0)
        rng = np.random.default_rng(0)
        for k, n, c in [("2d", 17, 2), ("3d", 25, 3)]:
            raw = rng.normal(size=(5, n, c))
            x, count = preprocess_sample(
                raw, np.array([True, False, True, True, True]), k
            )
            assert count == 1 and x.shape == (5, 24 * c)
            assert preprocess_sample(raw, np.zeros(5, bool), k)[0] is None
            for m in MODELS:
                print(k, m, x.shape, predict(x, m))
        check = metrics(np.array([-1.0, 0.0, 1.0]), np.array([0, 0, 1]))
        assert check["f1"] == check["ex95"] == 1
