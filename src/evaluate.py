"""Evaluate the best checkpoint on val (+ test, when there is one) and produce the report artifacts.

    python src/evaluate.py --out results/exp1

Writes to <out>/: per_class_val_test.csv, test_metrics.json, confusion_matrix.png,
                  worst_cases.png, best_cases.png
Use --splits val while you are still choosing between models, and score the test set only once, at the end.
Add --tta to also report horizontal-flip test-time augmentation (gain in an earlier run: about +0.0015 test mIoU).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from dataset import get_eval_loader, has_split
from metrics import confusion, evaluate, miou_present, precision_recall
from model import flip_channel_perm, load_checkpoint
from viz import make_palette, plot_confusion, show_cases


@torch.no_grad()
def per_image_scores(model, ds, device, C, n=600, bs=16, amp=True):
    """Per-image mIoU over classes present in the ground truth or the prediction."""
    model.eval()
    use_amp = amp and device.type == "cuda"
    n = min(n, len(ds))
    scores = []
    for x, y in tqdm(DataLoader(Subset(ds, range(n)), bs, shuffle=False, num_workers=0), desc="per-image"):
        x, y = x.to(device), y.to(device)
        with torch.autocast("cuda", enabled=use_amp):
            pred = model(x).argmax(1)
        for p, t in zip(pred, y):
            c = confusion(p, t, C).double().cpu().numpy()
            tp = np.diag(c)
            den = c.sum(0) + c.sum(1) - tp
            scores.append(float(np.nanmean(np.where(den > 0, tp / np.maximum(den, 1), np.nan))))
    return np.array(scores)


def no_nan(values):
    """NaN is not valid JSON: write it as null (class absent from both ground truth and prediction)."""
    return [None if np.isnan(v) else v for v in values]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/ATR_extracted")
    ap.add_argument("--out", default="results/exp1")
    ap.add_argument("--ckpt", default=None, help="default: <out>/best.pt")
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--splits", nargs="+", default=["val", "test"], choices=["val", "test"],
                    help="use only val while comparing models")
    ap.add_argument("--tta", action="store_true", help="also evaluate test with flip TTA")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ck = load_checkpoint(args.ckpt or out / "best.pt", device)
    names, C, merge, size = ck["class_names"], ck["num_classes"], ck["merge_classes"], ck["size"]
    flip_ch = flip_channel_perm(merge, C, device)
    print(f"checkpoint: epoch {ck['epoch']}, val mIoU {ck['val_mIoU']:.4f} ({ck.get('weights', 'raw')} weights)")

    splits = [sp for sp in ("val", "test") if sp in args.splits and has_split(args.root, sp)]
    if not splits:
        raise SystemExit(f"No {' or '.join(args.splits)} images found in {args.root}")
    loaders = {sp: get_eval_loader(args.root, sp, args.bs, size, merge, args.workers) for sp in splits}
    res = {sp: evaluate(model, dl, device, C, boundary=True) for sp, dl in loaders.items()}  # split -> (metrics, confusion matrix)
    has_test = "test" in res
    if not has_test:
        print("test split not scored: reporting validation only")
    rows = [(sp, *res[sp]) for sp in splits]
    tta_m = None
    if args.tta and has_test:
        tta_m, tta_conf = evaluate(model, loaders["test"], device, C, tta=True, flip_ch=flip_ch, boundary=True)
        rows.append(("test (flip TTA)", tta_m, tta_conf))

    print(f"{'split':16s} {'mIoU':>7s} {'mIoU(present)':>14s} {'mDice':>7s} {'boundary':>9s} {'fgAcc':>7s} {'F1':>7s} {'pixAcc':>7s}")
    for name, m, c in rows:
        mp, absent = miou_present(c, m, names)
        print(f"{name:16s} {m['mIoU']:7.4f} {mp:14.4f} {m['mDice']:7.4f} {m['boundary_mIoU']:9.4f} {m['fg_acc']:7.4f} {m['f1']:7.4f} "
              f"{m['pixel_acc']:7.4f}"
              + (f"   (no GT pixels: {absent})" if absent else ""))

    # ---- per-class table ---------------------------------------------------- #
    per_class = pd.DataFrame({"class": names})
    for sp in splits:
        m, c = res[sp]
        prec, rec = precision_recall(c)
        per_class[f"{sp}_IoU"] = np.round(m["iou"], 4)
        per_class[f"{sp}_Dice"] = np.round(m["dice"], 4)
        per_class[f"{sp}_boundary_IoU"] = np.round(m["boundary_iou"], 4)
        per_class[f"{sp}_precision"] = np.round(prec, 4)  # empty = class never predicted
        per_class[f"{sp}_recall"] = np.round(rec, 4)      # empty = class not in the ground truth
        per_class[f"{sp}_GT_share_%"] = (c.sum(1).double() / c.sum().double() * 100).cpu().numpy().round(3)
    if tta_m:
        per_class["test_IoU_TTA"] = np.round(tta_m["iou"], 4)
    freq_path = out / "class_freq.npy"
    if freq_path.exists():
        per_class["train_pixel_share_%"] = (np.load(freq_path) * 100).round(2)
    print(per_class.to_string(index=False))
    per_class.to_csv(out / "per_class_val_test.csv", index=False)

    # ---- figures: confusion matrix, best / worst images ---------------------- #
    fig_split = "test" if has_test else "val"
    plot_confusion(res[fig_split][1], names, out / "confusion_matrix.png",
                   title=f"Normalized confusion matrix ({fig_split})")
    palette = make_palette(C)
    ds = loaders[fig_split].dataset
    scores = per_image_scores(model, ds, device, C, n=len(ds))
    per_image = {"split": fig_split, "images": len(scores), "mean": float(scores.mean()),
                 "median": float(np.median(scores)), "p10": float(np.percentile(scores, 10)),
                 "min": float(scores.min())}
    print("per-image mIoU:", {k: round(v, 3) if isinstance(v, float) else v for k, v in per_image.items()})
    order = np.argsort(scores)
    show_cases(model, ds, order[:6], scores, names, palette, device, out / "worst_cases.png", f"Worst {fig_split} cases")
    show_cases(model, ds, order[-4:][::-1], scores, names, palette, device, out / "best_cases.png",
               f"Best {fig_split} cases")

    # ---- everything the report quotes, in one file ---------------------------- #
    summary = {"checkpoint_epoch": ck["epoch"], "class_names": names, "per_image_mIoU": per_image,
               "test_mIoU_flip_tta": tta_m["mIoU"] if tta_m else None}
    for sp in splits:
        m, c = res[sp]
        mp, absent = miou_present(c, m, names)
        summary.update({f"{sp}_images": len(loaders[sp].dataset), f"{sp}_mIoU": m["mIoU"],
                        f"{sp}_mIoU_present_classes": mp, f"{sp}_classes_without_gt": absent,
                        f"{sp}_mDice": m["mDice"], f"{sp}_pixel_acc": m["pixel_acc"], f"{sp}_iou": no_nan(m["iou"]),
                        f"{sp}_dice": no_nan(m["dice"]), f"{sp}_boundary_mIoU": m["boundary_mIoU"],
                        f"{sp}_boundary_iou": no_nan(m["boundary_iou"]), f"{sp}_foreground_acc": m["fg_acc"],
                        f"{sp}_mean_precision": m["precision"], f"{sp}_mean_recall": m["recall"], f"{sp}_f1": m["f1"],
                        f"{sp}_confusion_rows_gt_cols_pred": c.cpu().tolist()})
    (out / "test_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"saved metrics and figures to {out}/")


if __name__ == "__main__":
    main()
