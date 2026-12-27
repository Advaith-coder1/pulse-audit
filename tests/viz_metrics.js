// viz_metrics.js - reproduces the visualizer's synthetic-page metrics for seeds 1..20 with the real JS detector.
// Run: js-exec tests/viz_metrics.js   (page generation copied from visualizer/index.html; keep in sync)
// detector.js - JavaScript port of detector.py: detect square checkboxes and classify each as checked or empty.
// Pipeline: grayscale -> adaptive threshold (box mean via integral image) -> 8-connected components ->
// size/aspect/filled-extent filters -> duplicate and nested-box removal -> inner-crop ink fraction -> classify.
'use strict';

const DEFAULTS = {
  minSide: 12, maxSide: 120, blockSize: 31, cConst: 10, aspectTol: 0.25, minExtent: 0.75,
  innerMargin: 0.20, fillThreshold: 0.12,
};

// Ink = pixel darker than (local box mean - cConst). Plain box mean, not OpenCV's Gaussian-weighted mean.
function adaptiveInk(gray, w, h, blockSize, cConst) {
  const r = (blockSize - 1) >> 1;
  const W = w + 1;
  const integ = new Float64Array(W * (h + 1));
  for (let y = 0; y < h; y++) {
    let rowSum = 0;
    for (let x = 0; x < w; x++) {
      rowSum += gray[y * w + x];
      integ[(y + 1) * W + (x + 1)] = integ[y * W + (x + 1)] + rowSum;
    }
  }
  const ink = new Uint8Array(w * h);
  for (let y = 0; y < h; y++) {
    const y0 = Math.max(0, y - r), y1 = Math.min(h - 1, y + r) + 1;
    for (let x = 0; x < w; x++) {
      const x0 = Math.max(0, x - r), x1 = Math.min(w - 1, x + r) + 1;
      const sum = integ[y1 * W + x1] - integ[y0 * W + x1] - integ[y1 * W + x0] + integ[y0 * W + x0];
      const mean = sum / ((x1 - x0) * (y1 - y0));
      ink[y * w + x] = gray[y * w + x] < mean - cConst ? 1 : 0;
    }
  }
  return ink;
}

// 8-connected components of ink pixels, each reported as a bounding box.
function findComponents(ink, w, h) {
  const label = new Uint8Array(w * h);
  const stack = new Int32Array(w * h);
  const comps = [];
  for (let i = 0; i < w * h; i++) {
    if (!ink[i] || label[i]) continue;
    let sp = 0;
    stack[sp++] = i; label[i] = 1;
    let minx = w, miny = h, maxx = -1, maxy = -1;
    while (sp > 0) {
      const p = stack[--sp];
      const x = p % w, y = (p - x) / w;
      if (x < minx) minx = x; if (x > maxx) maxx = x;
      if (y < miny) miny = y; if (y > maxy) maxy = y;
      for (let dy = -1; dy <= 1; dy++) {
        for (let dx = -1; dx <= 1; dx++) {
          const nx = x + dx, ny = y + dy;
          if (nx < 0 || ny < 0 || nx >= w || ny >= h) continue;
          const q = ny * w + nx;
          if (ink[q] && !label[q]) { label[q] = 1; stack[sp++] = q; }
        }
      }
    }
    comps.push({ x: minx, y: miny, w: maxx - minx + 1, h: maxy - miny + 1 });
  }
  return comps;
}

// Fraction of the bounding box enclosed by ink: pixels not reachable from the box border
// through non-ink pixels. A closed square outline encloses its interior; an X or line does not.
function filledExtent(ink, w, h, b) {
  const bw = b.w, bh = b.h, total = bw * bh;
  const reach = new Uint8Array(total);
  const queue = new Int32Array(total);
  let qh = 0, qt = 0, reachable = 0;
  const tryPush = (lx, ly) => {
    const k = ly * bw + lx;
    if (reach[k]) return;
    if (ink[(b.y + ly) * w + (b.x + lx)]) return;
    reach[k] = 1; queue[qt++] = k; reachable++;
  };
  for (let lx = 0; lx < bw; lx++) { tryPush(lx, 0); tryPush(lx, bh - 1); }
  for (let ly = 0; ly < bh; ly++) { tryPush(0, ly); tryPush(bw - 1, ly); }
  while (qh < qt) {
    const k = queue[qh++];
    const lx = k % bw, ly = (k - lx) / bw;
    if (lx > 0) tryPush(lx - 1, ly);
    if (lx < bw - 1) tryPush(lx + 1, ly);
    if (ly > 0) tryPush(lx, ly - 1);
    if (ly < bh - 1) tryPush(lx, ly + 1);
  }
  return (total - reachable) / total;
}

function findSquareCandidates(ink, w, h, o) {
  const out = [];
  for (const c of findComponents(ink, w, h)) {
    if (c.w < o.minSide || c.h < o.minSide || c.w > o.maxSide || c.h > o.maxSide) continue;
    if (Math.abs(c.w / c.h - 1) > o.aspectTol) continue;
    if (filledExtent(ink, w, h, c) < o.minExtent) continue;
    out.push(c);
  }
  return out;
}

function interArea(a, b) {
  const iw = Math.min(a.x + a.w, b.x + b.w) - Math.max(a.x, b.x);
  const ih = Math.min(a.y + a.h, b.y + b.h) - Math.max(a.y, b.y);
  return iw > 0 && ih > 0 ? iw * ih : 0;
}

// Drop duplicates (IoU >= 0.5) and boxes mostly inside a larger kept box (>= 90%).
function dedupe(boxes, iouThresh = 0.5, containThresh = 0.9) {
  const ordered = boxes.slice().sort((p, q) => q.w * q.h - p.w * p.h);
  const kept = [];
  for (const b of ordered) {
    const area = b.w * b.h;
    const bad = kept.some((k) => {
      const inter = interArea(b, k);
      const union = area + k.w * k.h - inter;
      return inter / union >= iouThresh || inter / area >= containThresh;
    });
    if (!bad) kept.push(b);
  }
  kept.sort((p, q) => (p.y - q.y) || (p.x - q.x));
  return kept;
}

function innerFill(ink, w, h, b, margin) {
  const m = Math.round(Math.min(b.w, b.h) * margin);
  const x0 = b.x + m, y0 = b.y + m, x1 = b.x + b.w - m, y1 = b.y + b.h - m;
  if (x1 <= x0 || y1 <= y0) return 0;
  let n = 0;
  for (let y = y0; y < y1; y++) for (let x = x0; x < x1; x++) n += ink[y * w + x];
  return n / ((x1 - x0) * (y1 - y0));
}

// Full pipeline on a {w, h, gray} image. Returns { results, w, h, gray }.
function detectCheckboxes(img, options) {
  const o = Object.assign({}, DEFAULTS, options || {});
  if (o.blockSize < 3 || o.blockSize % 2 === 0) throw new Error('blockSize must be an odd integer >= 3');
  const ink = adaptiveInk(img.gray, img.w, img.h, o.blockSize, o.cConst);
  const boxes = dedupe(findSquareCandidates(ink, img.w, img.h, o));
  const results = boxes.map((b) => {
    const fill = innerFill(ink, img.w, img.h, b, o.innerMargin);
    return { x: b.x, y: b.y, w: b.w, h: b.h, fillRatio: Math.round(fill * 10000) / 10000, checked: fill >= o.fillThreshold };
  });
  return { results, w: img.w, h: img.h, gray: img.gray };
}

// Draws outlines on an RGB copy: green = checked, red = empty, blue = inner measurement region.
function annotateRGB(img, results, innerMargin) {
  const rgb = new Uint8Array(img.w * img.h * 3);
  for (let i = 0; i < img.w * img.h; i++) rgb[i * 3] = rgb[i * 3 + 1] = rgb[i * 3 + 2] = img.gray[i];
  const put = (x, y, c) => {
    if (x < 0 || y < 0 || x >= img.w || y >= img.h) return;
    const p = (y * img.w + x) * 3; rgb[p] = c[0]; rgb[p + 1] = c[1]; rgb[p + 2] = c[2];
  };
  const rect = (x0, y0, x1, y1, c, t) => {
    for (let k = 0; k < t; k++) {
      for (let x = x0; x <= x1; x++) { put(x, y0 + k, c); put(x, y1 - k, c); }
      for (let y = y0; y <= y1; y++) { put(x0 + k, y, c); put(x1 - k, y, c); }
    }
  };
  for (const r of results) {
    rect(r.x, r.y, r.x + r.w - 1, r.y + r.h - 1, r.checked ? [0, 200, 0] : [255, 0, 0], 2);
    if (innerMargin !== undefined) {
      const m = Math.round(Math.min(r.w, r.h) * innerMargin);
      rect(r.x + m, r.y + m, r.x + r.w - 1 - m, r.y + r.h - 1 - m, [0, 0, 255], 1);
    }
  }
  return rgb;
}


const W = 360, H = 200, S = 30, OUT = 2;
const COLS = [40, 120, 200, 280], ROWS = [20, 60, 100, 140];
function rng(seed) { let s = seed >>> 0; return () => ((s = (Math.imul(s, 1664525) + 1013904223) >>> 0) / 4294967296); }
function buildPage(seed) {
  const r = rng(seed);
  const gray = new Uint8Array(W * H).fill(255);
  const setPx = (x, y) => { if (x >= 0 && y >= 0 && x < W && y < H) gray[y * W + x] = 0; };
  const stamp = (cx, cy) => { for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) setPx(cx + dx, cy + dy); };
  const line = (x0, y0, x1, y1) => { const n = Math.max(Math.abs(x1 - x0), Math.abs(y1 - y0)); for (let s = 0; s <= n; s++) stamp(Math.round(x0 + (x1 - x0) * s / n), Math.round(y0 + (y1 - y0) * s / n)); };
  const truth = [];
  for (const y of ROWS) for (const x of COLS) {
    const checked = r() < 0.45;
    for (let yy = y; yy < y + S; yy++) for (let xx = x; xx < x + S; xx++) {
      if (xx < x + OUT || xx >= x + S - OUT || yy < y + OUT || yy >= y + S - OUT) setPx(xx, yy);
    }
    if (checked) { line(x + 8, y + 8, x + S - 8, y + S - 8); line(x + S - 8, y + 8, x + 8, y + S - 8); }
    truth.push({ x, y, w: S, h: S, checked });
  }
  for (let x = 30; x < 330; x++) { setPx(x, 184); setPx(x, 185); }
  return { gray, truth };
}
let totalCells = 0, totalOk = 0, totalMissed = 0, totalExtra = 0, pages = 0;
for (let seed = 1; seed <= 20; seed++) {
  const { gray, truth } = buildPage(seed);
  const det = detectCheckboxes({ w: W, h: H, gray }).results;
  let ok = 0, missed = 0;
  const used = new Set();
  truth.forEach((t) => {
    const idx = det.findIndex((d, i) => !used.has(i) && Math.abs(d.x - t.x) <= 2 && Math.abs(d.y - t.y) <= 2);
    if (idx < 0) { missed++; return; }
    used.add(idx);
    if (det[idx].checked === t.checked) ok++;
  });
  const extra = det.length - used.size;
  totalCells += truth.length; totalOk += ok; totalMissed += missed; totalExtra += extra; pages++;
  console.log(`seed ${seed}: cells ${truth.length}, correct ${ok}, missed ${missed}, unmatched boxes ${extra}`);
}
console.log(`TOTAL pages ${pages}, cells ${totalCells}, correct ${totalOk} (${(100 * totalOk / totalCells).toFixed(2)}%), missed ${totalMissed}, unmatched boxes ${totalExtra}`);
