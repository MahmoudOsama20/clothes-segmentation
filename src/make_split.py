"""Create splits/atr_split.json: fixed train / val / test rows for the ATR parquet files.

    python src/make_split.py --data-dir data/ATRDataset/data --out splits/atr_split.json

You only need this to check how the split was made: convert_parquet.py reads the finished file.

1. Every image gets a feature vector from an ImageNet ResNet34. Pairs with cosine similarity above
   --threshold are linked. At 0.90 these are exact copies and mostly photos from the same shoot
   (chosen by looking at sample pairs; a few looser matches are linked too, which does no harm).
2. Linked images form groups, and a group is never divided between splits.
3. Out of --trials random group-wise splits, the one whose val and test best match the whole dataset
   is kept: share of images containing each of the 18 labels, and pixel share of each label.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq
import torch
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from tqdm import tqdm

from dataset import MEAN, STD


def decode(raw, flag):
    return cv2.imdecode(np.frombuffer(raw["bytes"], np.uint8), flag)


@torch.inference_mode()
def read_features(files, device, batch=256):
    """L2-normalized ResNet34 features and pixel counts per ATR label, one row per image."""
    from torchvision.models import ResNet34_Weights, resnet34
    net = resnet34(weights=ResNet34_Weights.IMAGENET1K_V1)
    net.fc = torch.nn.Identity()
    net = net.eval().to(device)
    mean, std = (torch.tensor(v, device=device).view(1, 3, 1, 1) for v in (MEAN, STD))
    feats, counts = [], []
    for f in files:
        pf = pq.ParquetFile(f)
        for b in tqdm(pf.iter_batches(batch, columns=["image", "mask"]), total=-(-pf.metadata.num_rows // batch), desc=Path(f).name):
            rows = b.to_pylist()
            x = np.stack([cv2.resize(decode(r["image"], cv2.IMREAD_REDUCED_COLOR_2), (128, 192),
                                     interpolation=cv2.INTER_AREA)[..., ::-1] for r in rows])
            x = torch.from_numpy(x).to(device).permute(0, 3, 1, 2).float() / 255
            feats.append(torch.nn.functional.normalize(net((x - mean) / std)).cpu().numpy())
            for r in rows:
                m = decode(r["mask"], cv2.IMREAD_UNCHANGED)
                counts.append(np.bincount((m[..., 0] if m.ndim == 3 else m).ravel(), minlength=18)[:18])
    return np.concatenate(feats), np.stack(counts)


def link_groups(feats, threshold):
    """Group id per image: connected components of the 'similarity above threshold' graph."""
    n, src, dst = len(feats), [], []
    for s in range(0, n, 1500):
        i, j = np.where(feats[s:s + 1500] @ feats.T > threshold)
        src.append(i + s)
        dst.append(j)
    src, dst = np.concatenate(src), np.concatenate(dst)
    return connected_components(coo_matrix((np.ones(len(src)), (src, dst)), (n, n)), directed=False)[1]


def take(order, sizes, target):
    """First groups in `order` that add up to exactly `target` images."""
    picked, total = [], 0
    for g in order:
        if total + sizes[g] <= target:
            picked.append(g)
            total += sizes[g]
            if total == target:
                break
    return picked


def make_split(group, counts, n_val, n_test, trials, seed):
    sizes = np.bincount(group)
    g_presence = np.zeros((len(sizes), 18))
    g_pixels = np.zeros((len(sizes), 18))
    np.add.at(g_presence, group, counts > 0)
    np.add.at(g_pixels, group, counts / counts.sum(1, keepdims=True))
    want = np.concatenate([g_presence.sum(0), g_pixels.sum(0)]) / len(group)
    stats = np.concatenate([g_presence, g_pixels], axis=1)

    rng, best = np.random.RandomState(seed), (np.inf, None, None)
    for _ in range(trials):
        order = rng.permutation(len(sizes))
        test = take(order, sizes, n_test)
        used = set(test)
        val = take([g for g in order[:4 * (n_val + n_test)] if g not in used], sizes, n_val)
        worst = max(np.abs(stats[s].sum(0) / n / want - 1).max() for s, n in ((test, n_test), (val, n_val)))
        if worst < best[0]:
            best = (worst, val, test)
    return best


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out", default="splits/atr_split.json")
    ap.add_argument("--threshold", type=float, default=0.90)
    ap.add_argument("--val", type=int, default=700)
    ap.add_argument("--test", type=int, default=1000)
    ap.add_argument("--trials", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    files = sorted(Path(a.data_dir).glob("train-*.parquet"))
    if not files:
        raise SystemExit(f"No train-*.parquet files found in {Path(a.data_dir).resolve()}")
    feats, counts = read_features(files, torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    group = link_groups(feats, a.threshold)
    worst, val, test = make_split(group, counts, a.val, a.test, a.trials, a.seed)

    rows = {"val": np.flatnonzero(np.isin(group, val)).tolist(), "test": np.flatnonzero(np.isin(group, test)).tolist()}
    linked = [np.flatnonzero(group == g).tolist() for g in np.flatnonzero(np.bincount(group) > 1)]
    print(f"{len(linked)} groups of similar images ({sum(map(len, linked))} images, largest {max(map(len, linked), default=0)})")
    print(f"val {len(rows['val'])}, test {len(rows['test'])}, train {len(group) - a.val - a.test}; "
          f"largest relative difference in any label share: {worst:.1%}")
    out = {"dataset": "mattmdjaga/human_parsing_dataset", "images": len(group),
           "note": "row numbers in file order, starting at 0; every row not listed in val or test is train",
           "threshold": a.threshold, "seed": a.seed, **rows, "similar_groups": linked}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(out, separators=(",", ":"))
    for key in ('"images"', '"note"', '"threshold"', '"val"', '"test"', '"similar_groups"'):
        text = text.replace(key, "\n" + key)
    Path(a.out).write_text(text + "\n", encoding="utf-8")
    print(f"saved {a.out}")
