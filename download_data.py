"""Download Divar real-estate ads and build a filtered residential-sell training CSV."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
TRAIN_OUT = DATA_DIR / "train_residential_sell.csv"
ALLOWED_CAT3 = {"apartment-sell", "house-villa-sell", "plot-old"}
DROP_TEXT_COLS = {"title", "description"}


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    print("Downloading real_estate_ads.csv from Hugging Face...")
    csv_path = hf_hub_download(
        repo_id="divarofficial/real_estate_ads",
        filename="real_estate_ads.csv",
        repo_type="dataset",
        local_dir=str(DATA_DIR / "hf_cache"),
    )
    print(f"Cached at: {csv_path}")

    print("Loading and filtering residential-sell ads...")
    # Stream in chunks to avoid loading the full ~780MB into RAM twice.
    chunks: list[pd.DataFrame] = []
    usecols = None
    for chunk in pd.read_csv(csv_path, chunksize=100_000, low_memory=False):
        if usecols is None:
            usecols = [c for c in chunk.columns if c not in DROP_TEXT_COLS]
        chunk = chunk[[c for c in usecols if c in chunk.columns]]
        mask = (chunk["cat2_slug"] == "residential-sell") & (
            chunk["cat3_slug"].isin(ALLOWED_CAT3)
        )
        filtered = chunk.loc[mask].copy()
        if not filtered.empty:
            chunks.append(filtered)
        print(f"  kept {len(filtered):,} / {len(chunk):,} from chunk")

    train = pd.concat(chunks, ignore_index=True)
    # Keep rows with a usable sale price.
    train = train[train["price_value"].notna() & (train["price_value"] > 0)].copy()
    train.to_csv(TRAIN_OUT, index=False)
    print(f"Wrote {len(train):,} rows -> {TRAIN_OUT}")


if __name__ == "__main__":
    main()
