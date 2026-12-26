"""Rebuild a submission from the saved network without retraining.

`python train.py` already writes submission.csv. This script exists for the one
thing that cannot be learned from train: the price level of the 1405 test set.
It re-applies the level calibration and can add a log-shift per category, which
is how category-specific inflation can be measured on the public leaderboard
(protocol in EXPERIMENT_LOG.md, "پروب دسته‌ای").

    python make_submission.py                                   # same file as train.py
    python make_submission.py --shift-plot 0.3 --out submissions/probe_plot.csv
"""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import numpy as np
import torch

from preprocess import CAT3
from train import (
    ARTIFACTS,
    CATEGORY_LOG_SHIFT,
    SUBMISSION_CSV,
    TEST_MEAN_LOG_PRICE,
    PriceMLP,
    calibrate_level,
    load_frames,
    predict_log,
    write_submission,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--target-mean", type=float, default=TEST_MEAN_LOG_PRICE, help="mean log1p(price) of the test set")
    parser.add_argument("--shift-apartment", type=float, default=CATEGORY_LOG_SHIFT[0], help="extra log shift for apartment-sell rows")
    parser.add_argument("--shift-house", type=float, default=CATEGORY_LOG_SHIFT[1], help="extra log shift for house-villa-sell rows")
    parser.add_argument("--shift-plot", type=float, default=CATEGORY_LOG_SHIFT[2], help="extra log shift for plot-old rows")
    parser.add_argument("--out", type=str, default=str(SUBMISSION_CSV))
    args = parser.parse_args()

    ckpt = torch.load(ARTIFACTS / "model.pt", map_location="cpu", weights_only=False)
    with open(ARTIFACTS / "features.pkl", "rb") as f:
        feats = pickle.load(f)
    data = load_frames()
    base_te = data["test"]

    model = PriceMLP(ckpt["in_dim"], hidden=tuple(ckpt["hidden"]), dropout=ckpt["dropout"])
    model.load_state_dict(ckpt["state_dict"])
    x_te = feats["builder"].transform(base_te, feats["encoder"].transform(base_te))
    per_cat = (args.shift_apartment, args.shift_house, args.shift_plot)
    cat = base_te["cat"].to_numpy()
    raw_log = predict_log(model, x_te, ckpt["y_mean"], ckpt["y_std"])
    log_pred, shift = calibrate_level(raw_log, cat, args.target_mean, per_cat)

    sub = write_submission(data["test_ids"], log_pred, Path(args.out))
    print(f"level shift = {shift:+.4f} log (x{np.exp(shift):.2f}), target mean = {args.target_mean:.4f}")
    for i, c in enumerate(CAT3):
        print(f"  {c:<18} share={np.mean(cat == i):.3f}  extra shift={per_cat[i]:+.3f}  mean log={log_pred[cat == i].mean():.4f}")
    print(f"wrote {args.out} ({len(sub):,} rows)")


if __name__ == "__main__":
    main()
