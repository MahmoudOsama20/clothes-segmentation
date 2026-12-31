// Recoloring in OKLab: take the new color, keep the garment's own light and shadow.
const toLinear = new Float32Array(256).map((_, i) => { const v = i / 255; return v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4; });
const fromLinear = new Uint8ClampedArray(4097).map((_, i) => { const v = i / 4096; return 255 * (v <= 0.0031308 ? 12.92 * v : 1.055 * v ** (1 / 2.4) - 0.055); });
const out8 = (v) => fromLinear[v <= 0 ? 0 : v >= 1 ? 4096 : Math.round(v * 4096)];

export function toLab(r, g, b) {
  r = toLinear[r]; g = toLinear[g]; b = toLinear[b];
  const l = Math.cbrt(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b);
  const m = Math.cbrt(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b);
  const s = Math.cbrt(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b);
  return [0.2104542553 * l + 0.793617785 * m - 0.0040720468 * s, 1.9779984951 * l - 2.428592205 * m + 0.4505937099 * s,
    0.0259040371 * l + 0.7827717662 * m - 0.808675766 * s];
}

function toRgb(L, a, b) {
  const l = (L + 0.3963377774 * a + 0.2158037573 * b) ** 3, m = (L - 0.1055613458 * a - 0.0638541728 * b) ** 3, s = (L - 0.0894841775 * a - 1.291485548 * b) ** 3;
  return [out8(4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s), out8(-1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s),
    out8(-0.0041960863 * l - 0.7034186147 * m + 1.707614701 * s)];
}

export const parseHex = (hex) => [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16));

/** Main color of one garment (median, so that a shirt under a jacket doesn't shift it): { lab, hex }. */
export function mainColor(rgba, labels, id) {
  const values = [[], [], []];
  for (let i = 0; i < labels.length; i += 3) if (labels[i] === id) toLab(rgba[4 * i], rgba[4 * i + 1], rgba[4 * i + 2]).forEach((v, q) => values[q].push(v));
  const lab = values.map((v) => (v.length ? Float32Array.from(v).sort()[v.length >> 1] : 0));
  return { lab, hex: "#" + toRgb(...lab).map((v) => v.toString(16).padStart(2, "0")).join("") };
}

const fade = (v, from, to) => Math.min(1, Math.max(0, (to - v) / (to - from)));

/**
 * Paint `hex` onto the garment in `dst`, blending at the edges with its soft mask.
 * keepOthers leaves parts whose color is far from the garment's main color as they are.
 */
export function recolor(src, dst, alpha, mean, hex, keepOthers) {
  const [L, A, B] = toLab(...parseHex(hex));
  for (let i = 0; i < alpha.length; i++) {
    let k = alpha[i] / 255;
    if (!k) continue;
    const j = 4 * i, [light, a, b] = toLab(src[j], src[j + 1], src[j + 2]);
    if (keepOthers) k *= fade(Math.abs(light - mean[0]), 0.3, 0.42) * fade(Math.hypot(a - mean[1], b - mean[2]), 0.1, 0.16);
    const Ln = Math.min(1, Math.max(0, L + (light - mean[0]) * 0.9));
    const chroma = Math.min(1, Ln / Math.max(L, 0.05)) * Math.min(1, (1 - Ln) / Math.max(1 - L, 0.05) + 0.35); // folds and highlights lose color
    const c = toRgb(Ln, A * chroma, B * chroma);
    for (let q = 0; q < 3; q++) dst[j + q] = dst[j + q] * (1 - k) + c[q] * k;
  }
}
