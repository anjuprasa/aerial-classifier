"""STEP 1 - put your zips in a folder and run:
    python -m src.prepare_data --zip_dir path/to/folder_with_zips
Extracts train/valid/test into data/classification/ and runs the audit."""
import argparse
from pathlib import Path

import config
from src.utils import unzip_datasets

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip_dir", default=str(config.ROOT / "data"), help="folder containing train*.zip valid*.zip test*.zip")
    a = ap.parse_args()
    unzip_datasets(Path(a.zip_dir), config.CLS_DATA_DIR)
    print("Done ->", config.CLS_DATA_DIR)
