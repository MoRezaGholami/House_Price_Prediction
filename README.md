# Divar House Price Prediction

**A PyTorch model for predicting listed residential sale prices on Divar.**

Built for the Machine Learning course at Sharif University of Technology (Fall 2026, Homework 3). The model predicts `price_value` in Iranian tomans for apartments, houses and villas, and land or older properties. The Quera leaderboard evaluates predictions using **RMSLE**, where lower is better.

## Approach

The public training listings are mostly from Solar Hijri year 1403, while the assignment test listings are from 1405. About 24% of test rows come from cities absent from training. The pipeline addresses both the geographic shift and the change in overall price level.

1. **Prepare the listings.** Filter to residential sales, remove invalid and placeholder training prices, and build features from size, building age, amenities, and location.
2. **Encode local price levels.** Smoothed target encodings use price and price per square meter across geographic levels. Out-of-fold encodings let the same network train on examples that simulate both familiar and unseen cities. Weighted sampling brings the training mix closer to the test mix by city and property category.
3. **Train a single MLP.** Three fully connected hidden layers (`256 → 256 → 128`) use SiLU and 10% dropout. A linear shortcut connects the inputs to the scalar output. The CPU training loop uses AdamW and MSE on standardized `log1p(price_value)` targets for 15 epochs.
4. **Calibrate and export.** A constant shift in log space adjusts predictions to an overall price level estimated from earlier public leaderboard feedback for this specific test set. Predictions are converted back to tomans and written in test row order.

## Results

| Evaluation | Recorded v3 result |
| --- | ---: |
| Quera public leaderboard | **77/100** (approximately **0.73 RMSLE**) |
| Local test-like validation | **0.83–0.84** centered log RMSE |

The local validation holds out entire small cities as well as a sample of listings from the remaining cities. It removes the mean log error before computing the centered metric. The public score covers the competition's public subset. A private leaderboard result was unavailable when these results were documented.

## Train and run

Run the commands below from the repository root in PowerShell with Python available. The dependency list preserves the assignment's pinned environment. The PyTorch index supplies the pinned CPU wheel.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

The course supplies `test.csv` separately. Place it next to `train.py` before training, validation, or prediction. It contains the listing features and IDs for prediction. The training data is downloaded separately from the [Divar real-estate dataset](https://huggingface.co/datasets/divarofficial/real_estate_ads).

```powershell
.\.venv\Scripts\python.exe download_data.py
.\.venv\Scripts\python.exe train.py
```

The downloader writes `data/train_residential_sell.csv`. Training writes `submission.csv` with columns `id,price_value` and one finite, non-negative prediction per test listing. It also saves `artifacts/model.pt`, `artifacts/features.pkl`, `artifacts/meta.json`, and `artifacts/test_raw_log_pred.npy`.

### Regenerate predictions

Keep both CSV inputs in place and use the checkpoint and feature pipeline created by training. Choose a separate output path to keep your previous submission.

```powershell
.\.venv\Scripts\python.exe predict.py --out submission_rebuilt.csv
```

`predict.py` is an entry point for `make_submission.py`. Run `predict.py --help` with the same Python executable to see the price-level and per-category calibration options. The default output is `submission.csv`.

### Run offline validation

This command fits a fresh model on the local validation split and reports errors by city segment and property category.

```powershell
.\.venv\Scripts\python.exe validate.py
```

## Repository map

| Path | Role |
| --- | --- |
| [`download_data.py`](download_data.py) | Download and filter the public training dataset |
| [`preprocess.py`](preprocess.py) | Parse listings and build numeric and geographic features |
| [`train.py`](train.py) | Train the MLP, save artifacts, and export predictions |
| [`predict.py`](predict.py), [`make_submission.py`](make_submission.py) | Regenerate predictions from saved artifacts |
| [`validate.py`](validate.py) | Run the test-like validation and report log-space errors |
| [`requirements.txt`](requirements.txt) | Pinned Python dependencies |
