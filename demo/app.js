import { CLASSES } from "./segment.js";
import { mainColor, recolor } from "./recolor.js";

const MAX_SIDE = 2000; // larger photos are reduced, to keep phones responsive
const NAMES = { "upper-clothes": "Top", hat: "Hat", skirt: "Skirt", pants: "Pants", dress: "Dress", belt: "Belt", shoes: "Shoes", bag: "Bag", scarf: "Scarf" };
const COLORS = [["Black", "#1d1d20"], ["White", "#f1efe9"], ["Grey", "#85898c"], ["Beige", "#c9ad86"], ["Brown", "#6b4530"], ["Burgundy", "#6d1a2d"],
  ["Red", "#c0282d"], ["Orange", "#d9752b"], ["Mustard", "#d3a129"], ["Olive", "#66702f"], ["Forest", "#1f5a40"], ["Teal", "#12797c"],
  ["Sky", "#7fb2d6"], ["Blue", "#2458b5"], ["Navy", "#1c2b4f"], ["Purple", "#6a3d91"], ["Pink", "#de8aa9"], ["Magenta", "#b52a75"]];

const $ = (id) => document.getElementById(id);
const view = $("view"), outline = $("outline"), ctx = view.getContext("2d", { willReadFrequently: true });
let photo = null, selected = 0, request = 0, worker = null, showOriginal = false;

// --- photo in ---------------------------------------------------------------
function startWorker() {
  worker = new Worker("worker.js", { type: "module" });
  worker.onmessage = ({ data }) => {
    if (data.type === "progress") busy(`Downloading the model: ${(data.got / 1e6).toFixed(0)} of ${(data.total / 1e6).toFixed(0)} MB`, data.got / data.total);
    else if (data.type === "stage") busy(data.text);
    else if (data.id === request) data.type === "result" ? showResult(data) : fail(data.text);
  };
  worker.onerror = () => fail("The model could not start in this browser. Try a recent version of Chrome, Edge, Firefox or Safari.");
}

async function open(blob) {
  const id = ++request;
  let bmp;
  try { bmp = await createImageBitmap(blob); } catch {
    $("status").textContent = "This file can't be opened as a photo. Use a JPEG, PNG or WebP file.";
    return;
  }
  if (id !== request) return;
  const s = Math.min(1, MAX_SIDE / Math.max(bmp.width, bmp.height)), w = Math.round(bmp.width * s), h = Math.round(bmp.height * s);
  view.width = outline.width = w;
  view.height = outline.height = h;
  ctx.fillStyle = "#fff"; // transparent PNGs get a white background
  ctx.fillRect(0, 0, w, h);
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(bmp, 0, 0, w, h);
  bmp.close();
  photo = { w, h, original: ctx.getImageData(0, 0, w, h), garments: [], labels: null };
  selected = 0;
  $("empty").hidden = true;
  $("frame").hidden = false;
  $("panel").hidden = $("compare").hidden = true;
  $("status").textContent = "";
  busy("Starting");
  if (!worker) startWorker();
  worker.postMessage({ id, rgba: photo.original.data, w, h });
}

function busy(text, part) {
  $("busy").hidden = !text;
  $("busyText").textContent = text || "";
  if (part === undefined) $("bar").removeAttribute("value"); else $("bar").value = part;
}

function fail(text) {
  busy("");
  $("status").textContent = `${text} Choose the photo again to retry.`;
  $("empty").hidden = false;
  $("frame").hidden = true;
}

// --- result -----------------------------------------------------------------
function showResult({ labels, counts, alpha, ms, threads }) {
  busy("");
  photo.labels = labels;
  photo.garments = CLASSES.map((name, id) => ({ id, name: NAMES[name], share: counts[id] / labels.length, alpha: alpha[id], color: null }))
    .filter((g) => g.name && g.share > 0.0005) // specks are almost always mistakes
    .sort((a, b) => b.share - a.share);
  for (const g of photo.garments) g.before = mainColor(photo.original.data, labels, g.id);
  view.dataset.threads = threads;
  view.dataset.ms = ms;
  if (!photo.garments.length) {
    $("status").textContent = "No clothes found. Try a photo with one person and the whole outfit in view.";
    $("empty").hidden = false;
    return;
  }
  $("panel").hidden = $("compare").hidden = false;
  setOriginal(false);
  select(photo.garments[0].id);
  $("status").textContent = `Found ${photo.garments.map((g) => g.name.toLowerCase()).join(", ")}. Tap a garment in the photo to choose it.`;
}

const current = () => photo?.garments.find((g) => g.id === selected);

function select(id) {
  selected = id;
  renderPanel();
  drawOutline();
}

function setColor(hex) {
  const g = current();
  if (!g) return;
  g.color = hex;
  setOriginal(false);
  renderPanel();
}

let queued = false;
function repaint() {
  if (queued) return;
  queued = true;
  requestAnimationFrame(() => {
    queued = false;
    const img = new ImageData(new Uint8ClampedArray(photo.original.data), photo.w, photo.h);
    if (!showOriginal) for (const g of photo.garments) if (g.color) recolor(photo.original.data, img.data, g.alpha, g.before.lab, g.color, $("keep").checked);
    ctx.putImageData(img, 0, 0);
  });
}

function setOriginal(on) {
  showOriginal = on;
  $("compare").setAttribute("aria-pressed", on);
  repaint();
}

function drawOutline() {
  const o = outline.getContext("2d"), { w, h, labels } = photo, img = o.createImageData(w, h);
  const t = Math.max(1, Math.round(Math.max(w, h) / 500));
  const inside = (x, y) => x >= 0 && y >= 0 && x < w && y < h && labels[y * w + x] === selected;
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    if (inside(x, y)) continue;
    const near = inside(x - t, y) || inside(x + t, y) || inside(x, y - t) || inside(x, y + t);
    const wide = near || inside(x - 2 * t, y) || inside(x + 2 * t, y) || inside(x, y - 2 * t) || inside(x, y + 2 * t);
    if (wide) img.data.set(near ? [255, 255, 255, 255] : [10, 30, 30, 170], 4 * (y * w + x));
  }
  o.putImageData(img, 0, 0);
}

function renderPanel() {
  const box = $("garments"), hadFocus = box.contains(document.activeElement);
  box.replaceChildren(...photo.garments.map((g) => {
    const b = document.createElement("button"), sw = document.createElement("span");
    b.type = "button";
    b.className = "garment";
    b.setAttribute("role", "radio");
    b.setAttribute("aria-checked", g.id === selected);
    b.tabIndex = g.id === selected ? 0 : -1;
    sw.className = "swatches";
    for (const hex of [g.before.hex, g.color]) if (hex) { const i = document.createElement("i"); i.style.background = hex; sw.append(i); }
    b.append(sw, g.name);
    b.addEventListener("click", () => select(g.id));
    return b;
  }));
  if (hadFocus) box.querySelector('[aria-checked="true"]').focus();
  const g = current(), name = g.name.toLowerCase();
  $("colorTitle").textContent = `New color for the ${name}`;
  $("saveOne").textContent = `Save the ${name} as a cutout`;
  $("reset").disabled = !g.color;
  for (const b of $("colors").children) b.setAttribute("aria-pressed", b.dataset.hex === g.color);
  if (g.color) $("custom").value = g.color;
}

// --- save -------------------------------------------------------------------
function save(canvas, name, type) {
  canvas.toBlob((blob) => {
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = name;
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 10000);
  }, type, 0.93);
}

/** Transparent PNG with only these garments, cropped to them, in their new colors. */
function cutout(garments) {
  const { w, h, original } = photo, img = new ImageData(new Uint8ClampedArray(original.data), w, h);
  for (const g of garments) if (g.color) recolor(original.data, img.data, g.alpha, g.before.lab, g.color, $("keep").checked);
  let x0 = w, y0 = h, x1 = -1, y1 = -1;
  for (let i = 0; i < w * h; i++) {
    let a = 0;
    for (const g of garments) a += g.alpha[i];
    img.data[4 * i + 3] = a;
    if (a > 8) { const x = i % w, y = (i - x) / w; x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y); }
  }
  const c = document.createElement("canvas");
  c.width = x1 - x0 + 1;
  c.height = y1 - y0 + 1;
  c.getContext("2d").putImageData(img, -x0, -y0);
  return c;
}

// --- events -----------------------------------------------------------------
for (const [name, hex] of COLORS) {
  const b = document.createElement("button");
  b.type = "button";
  b.dataset.hex = hex;
  b.style.background = hex;
  b.title = name;
  b.setAttribute("aria-label", name);
  b.addEventListener("click", () => setColor(hex));
  $("colors").append(b);
}
for (const b of document.querySelectorAll("[data-pick]")) b.addEventListener("click", () => $("file").click());
$("file").addEventListener("change", (e) => { if (e.target.files[0]) open(e.target.files[0]); e.target.value = ""; });
$("sample").addEventListener("click", async () => open(await (await fetch("sample.jpg")).blob()));
$("custom").addEventListener("input", (e) => setColor(e.target.value));
$("keep").addEventListener("change", repaint);
$("reset").addEventListener("click", () => setColor(null));
$("compare").addEventListener("click", () => setOriginal(!showOriginal));
$("savePhoto").addEventListener("click", () => { setOriginal(false); requestAnimationFrame(() => save(view, "recolored.jpg", "image/jpeg")); });
$("saveOne").addEventListener("click", () => save(cutout([current()]), `${current().name.toLowerCase()}.png`, "image/png"));
$("saveAll").addEventListener("click", () => save(cutout(photo.garments), "clothes.png", "image/png"));
$("garments").addEventListener("keydown", (e) => {
  const step = { ArrowDown: 1, ArrowRight: 1, ArrowUp: -1, ArrowLeft: -1 }[e.key];
  if (!step) return;
  e.preventDefault();
  const n = photo.garments.length, i = photo.garments.findIndex((g) => g.id === selected);
  select(photo.garments[(i + step + n) % n].id);
});
view.addEventListener("click", (e) => {
  if (!photo?.labels) return;
  const r = view.getBoundingClientRect(), x = Math.floor((e.clientX - r.left) / r.width * photo.w), y = Math.floor((e.clientY - r.top) / r.height * photo.h);
  const id = photo.labels[y * photo.w + x];
  if (photo.garments.some((g) => g.id === id)) select(id);
});
const stage = $("stage");
stage.addEventListener("dragover", (e) => { e.preventDefault(); stage.classList.add("over"); });
stage.addEventListener("dragleave", () => stage.classList.remove("over"));
stage.addEventListener("drop", (e) => { e.preventDefault(); stage.classList.remove("over"); if (e.dataTransfer.files[0]) open(e.dataTransfer.files[0]); });

window.demoLabels = () => photo?.labels; // lets a test compare the masks with src/infer.py

// Faster multi-threaded mode needs the service worker in control, which takes one reload on the first visit.
if ("serviceWorker" in navigator && window.isSecureContext) {
  navigator.serviceWorker.register("sw.js").then(() => navigator.serviceWorker.ready).then(() => {
    if (!window.crossOriginIsolated && !photo && !sessionStorage.getItem("reloaded")) {
      sessionStorage.setItem("reloaded", "1");
      location.reload();
    }
  }).catch(() => {});
}
