"""Segmentation metrics from a confusion matrix (rows = ground truth, cols = prediction)."""
import numpy as np
import torch
import torch.nn.functional as F

from model import predict_logits


def confusion(pred, target, num_classes):
    idx = target.reshape(-1) * num_classes + pred.reshape(-1)
    return torch.bincount(idx, minlength=num_classes ** 2).reshape(num_classes, num_classes)


def metrics_from_conf(conf):
    conf = conf.double().cpu().numpy()
    tp = np.diag(conf)
    fp = conf.sum(0) - tp
    fn = conf.sum(1) - tp
    with np.errstate(divide="ignore", invalid="ignore"):
        iou = np.where(tp + fp + fn > 0, tp / (tp + fp + fn), np.nan)
        dice = np.where(2 * tp + fp + fn > 0, 2 * tp / (2 * tp + fp + fn), np.nan)
    return dict(mIoU=float(np.nanmean(iou)), mDice=float(np.nanmean(dice)),
                pixel_acc=float(tp.sum() / conf.sum()), iou=iou.tolist(), dice=dice.tolist())


def precision_recall(conf):
    """Per-class (precision, recall); NaN where the class is never predicted / not in the ground truth."""
    conf = conf.double().cpu().numpy()
    tp, pred, gt = np.diag(conf), conf.sum(0), conf.sum(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(pred > 0, tp / pred, np.nan), np.where(gt > 0, tp / gt, np.nan)


def foreground_scores(conf):
    """The scores ATR papers usually report: accuracy on non-background pixels, and F1 from the class-averaged
    precision and recall. Classes that are never predicted / not in the ground truth are left out of the averages."""
    prec, rec = (float(np.nanmean(v)) for v in precision_recall(conf))
    c = conf.double().cpu().numpy()
    return dict(fg_acc=float(np.diag(c)[1:].sum() / max(c[1:].sum(), 1)), precision=prec, recall=rec,
                f1=2 * prec * rec / max(prec + rec, 1e-12))


def boundary_width(size, ratio=0.02):
    """Boundary IoU (Cheng et al., CVPR 2021) uses 2% of the image diagonal; here, of the square model input."""
    return max(1, round(ratio * size * 2 ** 0.5))


def inner_boundary(masks, d):
    """Pixels of each boolean mask (N, H, W) within d pixels of its edge. The image border counts as an edge."""
    outside = F.pad((~masks).float(), (d, d, d, d), value=1.0).unsqueeze(1)
    near = F.max_pool2d(F.max_pool2d(outside, (2 * d + 1, 1), 1), (1, 2 * d + 1), 1).squeeze(1) > 0
    return masks & near


def boundary_counts(pred, target, num_classes, d):
    """Per-class (intersection, union) of the boundary regions, added up over the batch."""
    inter = torch.zeros(num_classes, dtype=torch.long, device=pred.device)
    union = torch.zeros_like(inter)
    for c in range(num_classes):
        p, t = pred == c, target == c
        if p.any() or t.any():
            p, t = inner_boundary(p, d), inner_boundary(t, d)
            inter[c], union[c] = (p & t).sum(), (p | t).sum()
    return inter, union


def miou_present(conf, metrics, class_names):
    """mIoU over classes that actually occur in the ground truth.

    A class with no GT pixels but a few false positives would otherwise count as IoU 0.
    Returns (value, classes absent from the ground truth).
    """
    keep = conf.sum(1).cpu().numpy() > 0
    absent = [n for n, k in zip(class_names, keep) if not k]
    return float(np.nanmean(np.array(metrics["iou"])[keep])), absent


@torch.no_grad()
def evaluate(model, loader, device, num_classes, amp=True, criterion=None, tta=False, flip_ch=None, boundary=False):
    """Returns (metrics dict, confusion matrix). Loader must yield normalized float images.

    boundary=True adds Boundary IoU, which takes longer."""
    from tqdm import tqdm
    model.eval()
    use_amp = amp and device.type == "cuda"
    conf = torch.zeros(num_classes, num_classes, dtype=torch.long, device=device)
    total, n = 0.0, 0
    b_inter, b_union = torch.zeros(2, num_classes, dtype=torch.long, device=device)
    for x, y in tqdm(loader, desc="eval", leave=False):
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.autocast("cuda", enabled=use_amp):
            logits = predict_logits(model, x, tta, flip_ch)
            if criterion is not None:
                total += criterion(logits, y).item() * x.size(0)
        n += x.size(0)
        pred = logits.argmax(1)
        conf += confusion(pred, y, num_classes)
        if boundary:
            i, u = boundary_counts(pred, y, num_classes, boundary_width(y.shape[-1]))
            b_inter, b_union = b_inter + i, b_union + u
    m = metrics_from_conf(conf)
    m.update(foreground_scores(conf))
    if boundary:
        b = torch.where(b_union > 0, b_inter.double() / b_union.clamp(min=1), torch.nan).cpu().numpy()
        m.update(boundary_iou=b.tolist(), boundary_mIoU=float(np.nanmean(b)))
    m["loss"] = total / n if criterion is not None else None
    return m, conf
