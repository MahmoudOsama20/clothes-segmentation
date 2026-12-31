// Pre- and post-processing, written to give the same result as src/infer.py.
export const SIZE = 512;
export const CLASSES = ["background", "body", "hat", "upper-clothes", "skirt", "pants", "dress", "belt", "shoes", "bag", "scarf"];
const MEAN = [0.485, 0.456, 0.406], STD = [0.229, 0.224, 0.225];

// Python's round(): halves go to the even number
const pyRound = (v) => { const r = Math.round(v); return Math.abs(v % 1) === 0.5 && r % 2 ? r - 1 : r; };

// Sample positions for bilinear resizing with half-pixel centers (OpenCV INTER_LINEAR, PyTorch align_corners=False)
function samples(src, dst) {
  const lo = new Int32Array(dst), hi = new Int32Array(dst), t = new Float32Array(dst);
  for (let i = 0; i < dst; i++) {
    const p = Math.min(Math.max((i + 0.5) * src / dst - 0.5, 0), src - 1);
    lo[i] = Math.floor(p); hi[i] = Math.min(lo[i] + 1, src - 1); t[i] = p - lo[i];
  }
  return { lo, hi, t };
}

/** RGBA pixels -> normalized 1x3x512x512 input: keep the aspect ratio, pad with black. */
export function preprocess(rgba, w, h) {
  const s = SIZE / Math.max(h, w), nh = Math.max(1, pyRound(h * s)), nw = Math.max(1, pyRound(w * s));
  const top = (SIZE - nh) >> 1, left = (SIZE - nw) >> 1, plane = SIZE * SIZE;
  const x = new Float32Array(3 * plane), X = samples(w, nw), Y = samples(h, nh);
  for (let c = 0; c < 3; c++) {
    x.fill(-MEAN[c] / STD[c], c * plane, (c + 1) * plane);
    for (let r = 0; r < nh; r++) {
      const a = Y.lo[r] * w, b = Y.hi[r] * w, ty = Y.t[r], out = c * plane + (top + r) * SIZE + left;
      for (let q = 0; q < nw; q++) {
        const l = X.lo[q], u = X.hi[q], tx = X.t[q];
        const p0 = rgba[4 * (a + l) + c] * (1 - tx) + rgba[4 * (a + u) + c] * tx;
        const p1 = rgba[4 * (b + l) + c] * (1 - tx) + rgba[4 * (b + u) + c] * tx;
        x[out + q] = (Math.round(p0 * (1 - ty) + p1 * ty) / 255 - MEAN[c]) / STD[c];
      }
    }
  }
  return { x, box: { top, left, nh, nw } };
}

/** Logits -> { labels: class id per photo pixel, alpha: class id -> soft mask (0..255) for each garment found }. */
export function postprocess(logits, box, w, h) {
  const { top, left, nh, nw } = box, C = CLASSES.length, plane = SIZE * SIZE;
  const labels = new Uint8Array(w * h), counts = new Uint32Array(C);
  const X = samples(nw, w), Y = samples(nh, h);
  const row = new Float32Array(C * w), best = new Float32Array(w);
  const fillRow = (y) => {
    const ty = Y.t[y];
    for (let c = 0; c < C; c++) {
      const a = c * plane + (top + Y.lo[y]) * SIZE + left, b = c * plane + (top + Y.hi[y]) * SIZE + left;
      for (let q = 0; q < w; q++) {
        const l = X.lo[q], u = X.hi[q], tx = X.t[q];
        row[c * w + q] = (logits[a + l] * (1 - tx) + logits[a + u] * tx) * (1 - ty) + (logits[b + l] * (1 - tx) + logits[b + u] * tx) * ty;
      }
    }
  };
  const soft = Array.from({ length: C }, (_, c) => (c > 1 ? new Uint8ClampedArray(w * h) : null));
  for (let y = 0; y < h; y++) {
    fillRow(y);
    best.fill(-Infinity);
    for (let c = 0; c < C; c++) for (let q = 0; q < w; q++) if (row[c * w + q] > best[q]) { best[q] = row[c * w + q]; labels[y * w + q] = c; }
    for (let q = 0; q < w; q++) {
      counts[labels[y * w + q]]++;
      let sum = 0;
      for (let c = 0; c < C; c++) sum += (row[c * w + q] = Math.exp(row[c * w + q] - best[q]));
      // steeper than the raw probability, so that edges are soft but the garment itself is solid
      for (let c = 2; c < C; c++) soft[c][y * w + q] = ((row[c * w + q] / sum - 0.25) / 0.5) * 255;
    }
  }
  const alpha = {};
  for (let c = 2; c < C; c++) if (counts[c]) alpha[c] = soft[c];
  return { labels, counts: Array.from(counts), alpha };
}

// Mean over a (2r+1)x(2r+1) window, clipped at the borders
function boxMean(src, w, h, r) {
  const tmp = new Float32Array(w * h), out = new Float32Array(w * h);
  for (let y = 0; y < h; y++) {
    let sum = 0, n = 0;
    for (let x = -r; x < w; x++) {
      if (x + r < w) { sum += src[y * w + x + r]; n++; }
      if (x - r - 1 >= 0) { sum -= src[y * w + x - r - 1]; n--; }
      if (x >= 0) tmp[y * w + x] = sum / n;
    }
  }
  const sum = new Float64Array(w);
  let n = 0;
  for (let y = -r; y < h; y++) {
    if (y + r < h) { for (let x = 0; x < w; x++) sum[x] += tmp[(y + r) * w + x]; n++; }
    if (y - r - 1 >= 0) { for (let x = 0; x < w; x++) sum[x] -= tmp[(y - r - 1) * w + x]; n--; }
    if (y >= 0) for (let x = 0; x < w; x++) out[y * w + x] = sum[x] / n;
  }
  return out;
}

/**
 * Pull a soft mask onto the edges in the photo with a guided filter (He, Sun and Tang, ECCV 2010).
 * Used only for painting and cutouts: the class labels stay as the model gave them.
 */
export function refine(alpha, rgba, w, h) {
  const r = Math.max(2, Math.round(Math.max(w, h) / 160)), eps = 4e-4, pad = 3 * r;
  let x0 = w, y0 = h, x1 = -1, y1 = -1;
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) if (alpha[y * w + x]) {
    if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y;
  }
  if (x1 < 0) return alpha;
  x0 = Math.max(0, x0 - pad); y0 = Math.max(0, y0 - pad); x1 = Math.min(w - 1, x1 + pad); y1 = Math.min(h - 1, y1 + pad);
  const W = x1 - x0 + 1, H = y1 - y0 + 1, N = W * H, I = new Float32Array(N), P = new Float32Array(N);
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    const i = (y + y0) * w + x + x0, j = y * W + x;
    I[j] = (0.299 * rgba[4 * i] + 0.587 * rgba[4 * i + 1] + 0.114 * rgba[4 * i + 2]) / 255;
    P[j] = alpha[i] / 255;
  }
  const mI = boxMean(I, W, H, r), mP = boxMean(P, W, H, r), IP = boxMean(I.map((v, i) => v * P[i]), W, H, r), II = boxMean(I.map((v) => v * v), W, H, r);
  const a = new Float32Array(N), b = new Float32Array(N);
  for (let i = 0; i < N; i++) { a[i] = (IP[i] - mI[i] * mP[i]) / (II[i] - mI[i] * mI[i] + eps); b[i] = mP[i] - a[i] * mI[i]; }
  const mA = boxMean(a, W, H, r), mB = boxMean(b, W, H, r), out = new Uint8ClampedArray(w * h);
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    const j = y * W + x;
    out[(y + y0) * w + x + x0] = ((mA[j] * I[j] + mB[j] - 0.2) / 0.6) * 255;
  }
  return out;
}
