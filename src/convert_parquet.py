"""Convert the ATR parquet files into plain image / mask folders.

    python src/convert_parquet.py --data-dir data/ATRDataset/data --out-dir data/ATR_extracted

Works with https://huggingface.co/datasets/mattmdjaga/human_parsing_dataset, which has a single "train"
split of 17,706 images. splits/atr_split.json says which rows are val and test; the rest is train.
Files are named after their row number, so an image keeps its name in any split.

--split first-rows gives the older v1.x split instead (first 1,000 rows = val, no test set). It also accepts
folders that hold validation-*.parquet / test-*.parquet, which are then used as they are.

Output layout:
    OUT/{train,val[,test]}/images/00000.jpg
    OUT/{train,val[,test]}/masks/00000.png   (single-channel, pixel value = class id 0..17)
"""
import argparse
import io
import json
from itertools import islice
from pathlib import Path

import pyarrow.parquet as pq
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
        pf = pq.ParquetFile(p_file)
        pair = next((p for p in COLUMN_PAIRS if set(p) <= set(pf.schema_arrow.names)), None)
        if pair is None:
            raise SystemExit(f"{p_file}: expected columns {COLUMN_PAIRS}, found {pf.schema_arrow.names}")
        for batch in pf.iter_batches(256, columns=list(pair)):  # small batches: the whole file would need ~400 MB
            for row in batch.to_pylist():
                yield row[pair[0]], row[pair[1]]


def make_dirs(out_dir, split_name):
    dirs = [Path(out_dir) / split_name / kind for kind in ("images", "masks")]
    for d in dirs:
        if d.exists() and any(d.iterdir()):
            raise SystemExit(f"{d} already has files. Use an empty --out-dir, so that old and new splits don't mix.")
        d.mkdir(parents=True, exist_ok=True)
    return dirs


def save_pair(img, mask, img_dir, mask_dir, n):
    _to_pil(img).convert("RGB").save(img_dir / f"{n:05d}.jpg")
    _to_pil(mask).save(mask_dir / f"{n:05d}.png")


def extract_by_file(parquet_files, split_file, out_dir):
    split = json.loads(Path(split_file).read_text(encoding="utf-8"))
    total = sum(pq.ParquetFile(f).metadata.num_rows for f in parquet_files)
    if total != split["images"]:
        raise SystemExit(f"{split_file} is for {split['images']} images, but the parquet files hold {total}.")
    where = {row: name for name in ("val", "test") for row in split[name]}
    dirs = {name: make_dirs(out_dir, name) for name in ("train", "val", "test")}
    counts = dict.fromkeys(dirs, 0)
    for n, (img, mask) in enumerate(tqdm(iter_rows(parquet_files), total=total)):
        name = where.get(n, "train")
        save_pair(img, mask, *dirs[name], n)
        counts[name] += 1
    print(", ".join(f"{k}: {v} images" for k, v in counts.items()))


def extract_split(rows, split_name, out_dir):
    img_dir, mask_dir = make_dirs(out_dir, split_name)
    n = 0
    for n, (img, mask) in enumerate(tqdm(rows, desc=split_name), 1):
        save_pair(img, mask, img_dir, mask_dir, n - 1)
    print(f"{split_name}: {n} images")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True, help="folder containing the *.parquet files")
    ap.add_argument("--out-dir", default="data/ATR_extracted")
    ap.add_argument("--split", default="splits/atr_split.json", help="split file, or 'first-rows' for the v1.x split")
    ap.add_argument("--val-count", type=int, default=1000,
                    help="with --split first-rows: rows taken as validation when there is no validation-*.parquet")
    a = ap.parse_args()

    d = Path(a.data_dir)
    train_files, val_files, test_files = (sorted(d.glob(f"{s}-*.parquet")) for s in ("train", "validation", "test"))
    if not train_files:
        raise SystemExit(f"No train-*.parquet files found in {d.resolve()}")

    if a.split != "first-rows":
        if val_files or test_files:
            raise SystemExit("This folder has its own validation/test files. Use --split first-rows to keep them.")
        extract_by_file(train_files, a.split, a.out_dir)
        raise SystemExit(0)

    train_rows = iter_rows(train_files)
    extract_split(iter_rows(val_files) if val_files else islice(train_rows, a.val_count), "val", a.out_dir)
    extract_split(train_rows, "train", a.out_dir)
    if test_files:
        extract_split(iter_rows(test_files), "test", a.out_dir)
    else:
        print("No test-*.parquet files: no test split written (training and evaluation work without it).")
