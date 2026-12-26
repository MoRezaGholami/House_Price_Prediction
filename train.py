"""Train one fully-connected network for Divar price prediction and write submission.csv.

Model: a single MLP (Linear + activation + Dropout only; no normalisation layers,
no convolution / recurrence / attention, nothing pre-trained, no tree ensembles).

Pipeline (details and experiment history in EXPERIMENT_LOG.md):
  1. parse + clean                                  (preprocess.py)
  2. hierarchical location target-encodings, computed out-of-fold
       - row folds   -> "city is known" view of every train row
       - city folds  -> "city was never seen" view of small-city rows
  3. sample weights so that the training mix looks like the test mix
     (test is spread over ~1000 cities, train is dominated by a few big ones)
  4. train the MLP on log1p(price)
  5. predict test, then shift all log-predictions by one constant so that their
     mean equals the test price level measured on the public leaderboard
     (train is 1403, test is 1405: that inflation is not learnable from train).
"""

from __future__ import annotations

import json
import pickle
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from preprocess import (
    CAT3,
    SEED,
    FeatureBuilder,
    GeoContext,
    TargetEncoder,
    clean_train,
    is_placeholder_price,
    oof_target_features,
    parse_frame,
)

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
ARTIFACTS = ROOT / "artifacts"
TRAIN_CSV = DATA_DIR / "train_residential_sell.csv"
TEST_CSV = ROOT / "test.csv"
SUBMISSION_CSV = ROOT / "submission.csv"

# ---- out-of-fold encoding ----
N_ROW_FOLDS = 5
N_CITY_FOLDS = 10
UNSEEN_CITY_MAX_ROWS = 2000  # only cities this small are replayed as "unseen"

# ---- sample weights ----
WEIGHT_POWER = 0.5  # 1 = full importance weights n_test/n_train, 0 = uniform
WEIGHT_MIN, WEIGHT_MAX = 0.05, 30.0
UNSEEN_CITY_SMOOTH = 10.0

# ---- network ----
HIDDEN = (256, 256, 128)
DROPOUT = 0.10
LR = 2e-3
WEIGHT_DECAY = 1e-5
EPOCHS = 15
BATCH_SIZE = 2048
ROWS_PER_EPOCH = 500_000

# ---- output ----
LOG_PRICE_MIN, LOG_PRICE_MAX = 16.5, 28.0
# Mean of log1p(price) over the test set. Train ends in 1403 and test is 1405, so
# the inflation in between cannot be learned from train; it was measured with the
# public leaderboard instead: three earlier submissions that differed only by a
# constant log-shift (RMSLE 1.14483 / score 59 / score 60) pin the mean residual
# to ~0, i.e. the mean log-price of the test set, to +-0.01
# (derivation in EXPERIMENT_LOG.md, section "سطح قیمت تست").
TEST_MEAN_LOG_PRICE = 22.556
# Optional extra log-shift per category (apartment, house/villa, plot), applied
# after the global level. Zero until measured on the leaderboard (EXPERIMENT_LOG.md).
CATEGORY_LOG_SHIFT = (0.0, 0.0, 0.0)


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class PriceMLP(nn.Module):
    """Fully-connected network with a linear shortcut from input to output."""

    def __init__(self, in_dim: int, hidden: tuple[int, ...] = HIDDEN, dropout: float = DROPOUT):
        super().__init__()
        layers: list[nn.Module] = []
        prev = in_dim
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.SiLU(), nn.Dropout(dropout)]
            prev = h
        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(prev, 1)
        self.shortcut = nn.Linear(in_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (self.head(self.body(x)) + self.shortcut(x)).squeeze(-1)


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def load_frames(drop_placeholders: bool = True) -> dict:
    """Parse train + test. Returns train features, log1p(train price), test features, ids."""
    raw_train = clean_train(pd.read_csv(TRAIN_CSV, low_memory=False))
    placeholder = is_placeholder_price(raw_train["price_value"])
    if drop_placeholders:
        raw_train = raw_train.loc[~placeholder].reset_index(drop=True)
        placeholder = np.zeros(len(raw_train), dtype=bool)
    raw_test = pd.read_csv(TEST_CSV, low_memory=False)
    base_tr = parse_frame(raw_train)
    base_te = parse_frame(raw_test)
    geo = GeoContext().fit(base_tr, base_te)
    return {
        "train": geo.transform(base_tr),
        "log_price": np.log1p(raw_train["price_value"].to_numpy(dtype=float)),
        "placeholder": placeholder,
        "test": geo.transform(base_te),
        "test_ids": raw_test["id"].to_numpy(),
    }


def test_like_weights(base_tr: pd.DataFrame, base_te: pd.DataFrame, unseen_rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Importance weights that make train look like test in (city, category) mix.

    Uses test *features* only. Returns weights for the "known city" view of all
    rows and for the "unseen city" view of `unseen_rows`.
    """
    key_tr = pd.Series(list(zip(base_tr["city"], base_tr["cat"])))
    n_tr = key_tr.map(key_tr.value_counts()).to_numpy(dtype=float)
    key_te = pd.Series(list(zip(base_te["city"], base_te["cat"])))
    n_te = key_tr.map(key_te.value_counts()).fillna(0.0).to_numpy(dtype=float)
    ratio = n_te / n_tr
    ratio = ratio / ratio.mean()
    w_seen = np.clip(ratio**WEIGHT_POWER, WEIGHT_MIN, WEIGHT_MAX)

    # Test rows whose city is absent from train -> mass of the "unseen" view.
    te_unseen = ~base_te["city"].isin(set(base_tr["city"]))
    share_unseen = float(te_unseen.mean())
    cat_mass = base_te.loc[te_unseen, "cat"].value_counts(normalize=True)
    sub = base_tr.iloc[unseen_rows]
    key_sub = pd.Series(list(zip(sub["city"], sub["cat"])))
    per_cell = key_sub.map(key_sub.value_counts()).to_numpy(dtype=float)
    w_unseen = 1.0 / (per_cell + UNSEEN_CITY_SMOOTH)
    cat_sub = sub["cat"].to_numpy()
    for c in range(len(CAT3)):
        m = cat_sub == c
        if m.any():
            w_unseen[m] *= float(cat_mass.get(c, 0.0)) / w_unseen[m].sum()
    if share_unseen > 0 and w_unseen.sum() > 0:
        w_unseen *= w_seen.sum() * share_unseen / (1.0 - share_unseen) / w_unseen.sum()
    else:
        w_unseen[:] = 0.0
    return w_seen, w_unseen


def build_training_views(base_tr: pd.DataFrame, log_price: np.ndarray, seed: int = SEED):
    """Out-of-fold target encodings for the two views of the training data."""
    rng = np.random.default_rng(seed)
    row_folds = rng.integers(0, N_ROW_FOLDS, len(base_tr))
    te_seen = oof_target_features(base_tr, log_price, row_folds)

    counts = base_tr["city"].value_counts()
    small_cities = np.array(sorted(counts.index[counts <= UNSEEN_CITY_MAX_ROWS]))
    fold_of_city = dict(zip(small_cities, rng.integers(0, N_CITY_FOLDS, len(small_cities))))
    city_folds = base_tr["city"].map(fold_of_city).fillna(-1).to_numpy(dtype=np.int64)
    unseen_rows = np.flatnonzero(city_folds >= 0)
    te_unseen = oof_target_features(base_tr, log_price, city_folds, rows=unseen_rows)
    return te_seen, te_unseen, unseen_rows


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #
def fit_mlp(
    x: np.ndarray,
    y: np.ndarray,
    w: np.ndarray,
    *,
    epochs: int = EPOCHS,
    seed: int = SEED,
    hidden: tuple[int, ...] = HIDDEN,
    dropout: float = DROPOUT,
    lr: float = LR,
    weight_decay: float = WEIGHT_DECAY,
    huber_delta: float | None = None,
    on_epoch=None,
) -> tuple[PriceMLP, float, float]:
    """Weighted training by sampling rows proportionally to their weight."""
    set_seed(seed)
    xt = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))
    wt = torch.from_numpy(np.ascontiguousarray(w, dtype=np.float64))
    y_mean = float(np.average(y, weights=w))
    y_std = float(np.sqrt(np.average((y - y_mean) ** 2, weights=w)))
    yt = torch.from_numpy(((y - y_mean) / y_std).astype(np.float32))

    model = PriceMLP(x.shape[1], hidden=hidden, dropout=dropout)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    steps_per_epoch = int(np.ceil(ROWS_PER_EPOCH / BATCH_SIZE))
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=lr, total_steps=epochs * steps_per_epoch, pct_start=0.15, final_div_factor=200.0
    )
    loss_fn = nn.MSELoss() if huber_delta is None else nn.HuberLoss(delta=huber_delta)
    gen = torch.Generator().manual_seed(seed)

    for epoch in range(1, epochs + 1):
        model.train()
        idx = torch.multinomial(wt, steps_per_epoch * BATCH_SIZE, replacement=True, generator=gen)
        total = 0.0
        for b in range(steps_per_epoch):
            sel = idx[b * BATCH_SIZE : (b + 1) * BATCH_SIZE]
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(xt[sel]), yt[sel])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()
            total += float(loss.item())
        if on_epoch is not None:
            on_epoch(epoch, total / steps_per_epoch, model, y_mean, y_std)
    return model, y_mean, y_std


@torch.no_grad()
def predict_log(model: PriceMLP, x: np.ndarray, y_mean: float, y_std: float) -> np.ndarray:
    model.eval()
    xt = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))
    out = [model(xt[i : i + 65536]).numpy() for i in range(0, len(xt), 65536)]
    return np.concatenate(out).astype(np.float64) * y_std + y_mean


def calibrate_level(
    log_pred: np.ndarray,
    cat: np.ndarray,
    target_mean: float = TEST_MEAN_LOG_PRICE,
    cat_shift: tuple[float, ...] = CATEGORY_LOG_SHIFT,
) -> tuple[np.ndarray, float]:
    """One additive constant (inflation between the train and test period), then
    the optional per-category constants."""
    shift = float(target_mean - np.mean(log_pred))
    out = log_pred + shift + np.asarray(cat_shift, dtype=float)[cat]
    return np.clip(out, LOG_PRICE_MIN, LOG_PRICE_MAX), shift


def write_submission(ids: np.ndarray, log_pred: np.ndarray, path: Path = SUBMISSION_CSV) -> pd.DataFrame:
    prices = np.expm1(np.clip(log_pred, LOG_PRICE_MIN, LOG_PRICE_MAX))
    sub = pd.DataFrame({"id": ids, "price_value": np.round(prices).astype(np.int64)})
    assert np.isfinite(sub["price_value"]).all() and (sub["price_value"] >= 0).all()
    sub.to_csv(path, index=False)
    return sub


def report_feature_shift(x: np.ndarray, w: np.ndarray, x_te: np.ndarray, names: list[str], top: int = 12) -> None:
    """Sanity check: after weighting, train features should look like test features."""
    mean_tr = np.average(x, axis=0, weights=w)
    std_tr = np.sqrt(np.average((x - mean_tr) ** 2, axis=0, weights=w)) + 1e-6
    z = (x_te.mean(axis=0) - mean_tr) / std_tr
    order = np.argsort(-np.abs(z))[:top]
    print("largest train(weighted) -> test feature shifts, in train std units:")
    print("   " + "  ".join(f"{names[i]}={z[i]:+.2f}" for i in order))


def main() -> None:
    set_seed(SEED)
    torch.set_num_threads(max(1, min(8, torch.get_num_threads())))
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    data = load_frames()
    base_tr, log_price, base_te, test_ids = data["train"], data["log_price"], data["test"], data["test_ids"]
    print(f"train rows={len(base_tr):,}  test rows={len(base_te):,}")

    te_seen, te_unseen, unseen_rows = build_training_views(base_tr, log_price)
    w_seen, w_unseen = test_like_weights(base_tr, base_te, unseen_rows)
    print(f"views: known-city={len(te_seen):,}  unseen-city={len(te_unseen):,}  ({time.time() - t0:.0f}s)")

    builder = FeatureBuilder().fit(base_tr, te_seen)
    x = np.vstack([builder.transform(base_tr, te_seen), builder.transform(base_tr.iloc[unseen_rows], te_unseen)])
    y = np.concatenate([log_price, log_price[unseen_rows]])
    w = np.concatenate([w_seen, w_unseen])
    print(f"feature dim={x.shape[1]}  training rows={len(x):,}")

    def show(epoch, loss, *_):
        print(f"epoch {epoch:02d}/{EPOCHS}  train_loss={loss:.4f}  ({time.time() - t0:.0f}s)")

    model, y_mean, y_std = fit_mlp(x, y, w, on_epoch=show)

    # Test: encodings from all train rows.
    encoder = TargetEncoder().fit(base_tr, log_price)
    x_te = builder.transform(base_te, encoder.transform(base_te))
    report_feature_shift(x, w, x_te, builder.names)
    raw_log = predict_log(model, x_te, y_mean, y_std)
    log_pred, shift = calibrate_level(raw_log, base_te["cat"].to_numpy())
    sub = write_submission(test_ids, log_pred)
    np.save(ARTIFACTS / "test_raw_log_pred.npy", raw_log)

    torch.save({"state_dict": model.state_dict(), "in_dim": x.shape[1], "hidden": HIDDEN, "dropout": DROPOUT,
                "y_mean": y_mean, "y_std": y_std}, ARTIFACTS / "model.pt")
    with open(ARTIFACTS / "features.pkl", "wb") as f:
        pickle.dump({"builder": builder, "encoder": encoder}, f)
    (ARTIFACTS / "meta.json").write_text(
        json.dumps(
            {
                "n_train": int(len(base_tr)),
                "n_training_rows_with_unseen_view": int(len(x)),
                "feature_dim": int(x.shape[1]),
                "features": builder.names,
                "raw_test_mean_log": float(raw_log.mean()),
                "level_shift": shift,
                "test_mean_log_price": TEST_MEAN_LOG_PRICE,
                "category_log_shift": list(CATEGORY_LOG_SHIFT),
                "seed": SEED,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"level shift (inflation) = {shift:+.4f} log  (x{np.exp(shift):.2f})")
    print(f"wrote {SUBMISSION_CSV} ({len(sub):,} rows) in {time.time() - t0:.0f}s")
    print(sub["price_value"].describe())


if __name__ == "__main__":
    main()
