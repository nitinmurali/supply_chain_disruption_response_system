"""Download the Olist dataset from Kaggle using kagglehub."""

import shutil
from pathlib import Path

import kagglehub

from src.config import DATA_DIR


def download_dataset() -> Path:
    """Download the Olist dataset and copy CSVs into DATA_DIR.

    Requires either:
      - KAGGLE_USERNAME + KAGGLE_KEY environment variables, or
      - ~/.kaggle/kaggle.json credentials file.
    """
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    existing = list(DATA_DIR.glob("olist_*.csv"))
    if len(existing) >= 8:
        print(f"Dataset already present in {DATA_DIR} ({len(existing)} files). Skipping download.")
        return DATA_DIR

    print("Downloading Olist Brazilian E-Commerce dataset from Kaggle …")
    dataset_path = Path(kagglehub.dataset_download("olistbr/brazilian-ecommerce", force_download=True))
    print(f"Downloaded to cache: {dataset_path}")

    for csv_file in dataset_path.glob("*.csv"):
        dest = DATA_DIR / csv_file.name
        if not dest.exists():
            shutil.copy2(csv_file, dest)
            print(f"  Copied {csv_file.name}")

    print(f"Dataset ready in {DATA_DIR}")
    return DATA_DIR


if __name__ == "__main__":
    download_dataset()
