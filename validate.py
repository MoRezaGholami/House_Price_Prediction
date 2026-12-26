"""Offline estimate of the leaderboard RMSLE ("test-like" validation). Does not write a submission.

A random or time-based split of train says nothing about the leaderboard, because
the test set is a different population: ~1000 cities with a few ads each (24% of
rows in cities that are absent from train), fixed 42/32/26 category shares.
This script rebuilds that population from train:

  * 30% of the small cities (<=1000 ads) are removed completely and scored as
    "unseen city" rows, each city counting equally;
  * 20% of the remaining rows are held out and re-weighted so that every
    (city, category) cell weighs as much as it does in test.csv.

Reported sigma = weighted RMSE in log space after removing the mean error, i.e.
what the leaderboard shows once the single price-level constant is right.
On a split built the same way, the previous pipeline (public score 60,
RMSLE ~0.904) got sigma = 0.906, which is why this estimate is trusted.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from preprocess import CAT3, SEED, FeatureBuilder, TargetEncoder
from train import build_training_views, fit_mlp, load_frames, predict_log, set_seed, test_like_weights

HOLDOUT_CITY_FRACTION = 0.30
HOLDOUT_CITY_MAX_ROWS = 1000
HOLDOUT_ROW_FRACTION = 0.20


def make_split(base: pd.DataFrame, base_te: pd.DataFrame, seed: int = SEED):
    """Returns (is_train, is_val, val weight, segment label) for every train row."""
    rng = np.random.default_rng(seed)
    counts = base["city"].value_counts()
    held: list[str] = []
    for lo, hi in ((0, 30), (30, 100), (100, 300), (300, HOLDOUT_CITY_MAX_ROWS)):
        pool = np.array(sorted(c for c in counts.index if lo < counts[c] <= hi))
        held += rng.choice(pool, size=int(round(HOLDOUT_CITY_FRACTION * len(pool))), replace=False).tolist()
    in_held_city = base["city"].isin(held).to_numpy()
    is_val_seen = ~in_held_city & (rng.random(len(base)) < HOLDOUT_ROW_FRACTION)
    is_train = ~in_held_city & ~is_val_seen

    cat = base["cat"].to_numpy()
    te_unseen = ~base_te["city"].isin(set(base["city"]))
    weight = np.zeros(len(base))
    # Unseen-city rows: test mass per category, every held-out city equally important.
    for c, n_te in base_te.loc[te_unseen, "cat"].value_counts().items():
        m = in_held_city & (cat == c)
        per_city = base.loc[m, "city"].map(base.loc[m, "city"].value_counts()).to_numpy(dtype=float)
        weight[m] = (1.0 / per_city) / (1.0 / per_city).sum() * n_te
    # Known-city rows: each (city, category) cell gets its test count.
    te_cell = pd.Series(list(zip(base_te.loc[~te_unseen, "city"], base_te.loc[~te_unseen, "cat"]))).value_counts()
    keys = pd.Series(list(zip(base.loc[is_val_seen, "city"], base.loc[is_val_seen, "cat"])))
    w_seen = (keys.map(te_cell).fillna(0.0) / keys.map(keys.value_counts())).to_numpy(dtype=float)
    weight[is_val_seen] = w_seen * (~te_unseen).sum() / w_seen.sum()

    n_city_train = base["city"].map(base.loc[is_train, "city"].value_counts()).fillna(0).to_numpy()
    segment = np.where(
        in_held_city,
        "unseen city",
        np.where(n_city_train <= 300, "city <=300 ads", np.where(n_city_train <= 3000, "city <=3k ads", "city >3k ads")),
    )
    return is_train, in_held_city | is_val_seen, weight, segment


def summarize(title: str, err: np.ndarray, w: np.ndarray, segment: np.ndarray, cat: np.ndarray) -> float:
    rows = []

    def add(label: str, m: np.ndarray) -> None:
        ww = w[m]
        if ww.sum() <= 0:
            return
        bias = float((ww * err[m]).sum() / ww.sum())
        rmse = float(np.sqrt((ww * err[m] ** 2).sum() / ww.sum()))
        rows.append({"segment": label, "test share": ww.sum() / w.sum(), "bias": bias, "rmse": rmse, "sigma": np.sqrt(max(rmse**2 - bias**2, 0.0))})

    add("ALL", w > 0)
    for s in ("unseen city", "city <=300 ads", "city <=3k ads", "city >3k ads"):
        add(s, segment == s)
    for i, c in enumerate(CAT3):
        add(c, cat == i)
    table = pd.DataFrame(rows)
    print(f"\n{title}")
    print(table.round(4).to_string(index=False))
    return float(table.loc[0, "sigma"])


def main() -> None:
    set_seed(SEED)
    torch.set_num_threads(max(1, min(8, torch.get_num_threads())))
    data = load_frames(drop_placeholders=False)
    base, log_price, placeholder, base_te = data["train"], data["log_price"], data["placeholder"], data["test"]
    is_train, is_val, weight, segment = make_split(base, base_te)

    fit_rows = is_train & ~placeholder  # placeholder prices are never used for fitting
    base_tr = base[fit_rows].reset_index(drop=True)
    y_tr = log_price[fit_rows]
    base_va = base[is_val].reset_index(drop=True)
    print(f"fit rows={len(base_tr):,}  validation rows={len(base_va):,}  (held-out cities: {base.loc[segment == 'unseen city', 'city'].nunique()})")

    te_seen, te_unseen, unseen_rows = build_training_views(base_tr, y_tr)
    w_seen, w_unseen = test_like_weights(base_tr, base_te, unseen_rows)
    builder = FeatureBuilder().fit(base_tr, te_seen)
    x = np.vstack([builder.transform(base_tr, te_seen), builder.transform(base_tr.iloc[unseen_rows], te_unseen)])
    y = np.concatenate([y_tr, y_tr[unseen_rows]])
    model, y_mean, y_std = fit_mlp(x, y, np.concatenate([w_seen, w_unseen]))

    encoder = TargetEncoder().fit(base_tr, y_tr)
    pred = predict_log(model, builder.transform(base_va, encoder.transform(base_va)), y_mean, y_std)
    err = pred - log_price[is_val]
    w, seg, cat = weight[is_val], segment[is_val], base_va["cat"].to_numpy()
    all_labels = summarize("Test-like validation, all labels (comparable to the leaderboard if test labels are as noisy as train)", err, w, seg, cat)
    real_labels = summarize("Same, placeholder prices (111111111, 123456789, ...) removed from the validation labels", err, np.where(placeholder[is_val], 0.0, w), seg, cat)
    print(f"\nexpected leaderboard RMSLE: between {real_labels:.3f} (clean test labels) and {all_labels:.3f} (test labels as noisy as train)")
    print("not covered here: prices of different regions / categories inflating differently between 1403 and 1405.")


if __name__ == "__main__":
    main()
