"""Convert the ATR parquet files into plain image / mask folders.

    python src/convert_parquet.py --data-dir data/ATRDataset/data --out-dir data/ATR_extracted

Works with https://huggingface.co/datasets/mattmdjaga/human_parsing_dataset, which has a single "train"
split of 17,706 images: the first --val-count rows become "val" and the rest "train" (the split used in
the report). If the folder also holds validation-*.parquet / test-*.parquet, those are used as they are.

Output layout:
    OUT/{train,val[,test]}/images/00000.jpg
    OUT/{train,val[,test]}/masks/00000.png   (single-channel, pixel value = class id 0..17)
"""
import argparse
import io
from itertools import islice
from pathlib import Path

import pandas as pd
from PIL import Image
from tqdm import tqdm

COLUMN_PAIRS = [("image", "mask"), ("pixel_values", "label")]  # (image column, mask column)


def _to_pil(raw):
    if isinstance(raw, dict) and "bytes" in raw:
        return Image.open(io.BytesIO(raw["bytes"]))
    if isinstance(raw, bytes):
        return Image.open(io.BytesIO(raw))
    return raw


def iter_rows(parquet_files):
    """Yield (image, mask) for every row, in file order."""
    for p_file in parquet_files:
        print(f"Reading {p_file}...")
        df = pd.read_parquet(p_file)
        pair = next((p for p in COLUMN_PAIRS if set(p) <= set(df.columns)), None)
        if pair is None:
            raise SystemExit(f"{p_file}: expected columns {COLUMN_PAIRS}, found {list(df.columns)}")
        yield from zip(df[pair[0]], df[pair[1]])


def extract_split(rows, split_name, out_dir):
    img_dir = Path(out_dir) / split_name / "images"
    mask_dir = Path(out_dir) / split_name / "masks"
    img_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)

    n = 0
    for n, (img, mask) in enumerate(tqdm(rows, desc=split_name), 1):
        _to_pil(img).convert("RGB").save(img_dir / f"{n - 1:05d}.jpg")
        _to_pil(mask).save(mask_dir / f"{n - 1:05d}.png")
    print(f"{split_name}: {n} images")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True, help="folder containing the *.parquet files")
    ap.add_argument("--out-dir", default="data/ATR_extracted")
    ap.add_argument("--val-count", type=int, default=1000,
                    help="rows taken from the start of train as validation when there is no validation-*.parquet")
    a = ap.parse_args()

    d = Path(a.data_dir)
    train_files, val_files, test_files = (sorted(d.glob(f"{s}-*.parquet")) for s in ("train", "validation", "test"))
    if not train_files:
        raise SystemExit(f"No train-*.parquet files found in {d.resolve()}")

    train_rows = iter_rows(train_files)
    extract_split(iter_rows(val_files) if val_files else islice(train_rows, a.val_count), "val", a.out_dir)
    extract_split(train_rows, "train", a.out_dir)
    if test_files:
        extract_split(iter_rows(test_files), "test", a.out_dir)
    else:
        print("No test-*.parquet files: no test split written (training and evaluation work without it).")
