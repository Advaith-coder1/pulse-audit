// detector.js - JavaScript port of detector.py: detect square checkboxes and classify each as checked or empty.
// Pipeline: grayscale -> adaptive threshold (box mean via integral image) -> 8-connected components ->
// square-outline test on isolated regions and on pairs of vertical strokes -> duplicate and nested-box
// removal -> inner-crop ink fraction -> classify.
'use strict';

const DEFAULTS = {
  minSide: 12, maxSide: 120, blockSize: 31, cConst: 10, aspectTol: 0.25, minSupport: 0.75,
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

// How far from the bounding-box edge an outline may sit, to allow for skew and thick lines.
function band(side) { return Math.max(2, Math.round(side * 0.12)); }

// For the columns (or rows, if byRow) of a rectangle: the fraction that contain ink, and the longest
// stretch that doesn't. A rectangle that leaves the page counts as empty.
function scan(ink, w, h, x0, y0, rw, rh, byRow) {
  const outer = byRow ? rh : rw, inner = byRow ? rw : rh;
  if (x0 < 0 || y0 < 0 || x0 + rw > w || y0 + rh > h) return { covered: 0, gap: outer };
  let n = 0, run = 0, gap = 0;
  for (let i = 0; i < outer; i++) {
    let hit = false;
    for (let j = 0; j < inner && !hit; j++) hit = ink[byRow ? (y0 + i) * w + x0 + j : (y0 + j) * w + x0 + i] === 1;
    if (hit) { n++; run = 0; } else gap = Math.max(gap, ++run);
  }
  return { covered: n / outer, gap };
}
function coverage(...args) { return scan(...args).covered; }

// How far the middle of a side bulges past its ends, in px. Skew tilts a side but doesn't bow it.
// inkAt(i, d) reads the pixel i along the side and d in from the edge.
function bow(inkAt, length, depthLimit) {
  const depth = [];
  for (let i = 0; i < length; i++) {
    for (let d = 0; d < depthLimit; d++) if (inkAt(i, d)) { depth.push(d); break; }
  }
  const third = Math.ceil(depth.length / 3);
  const median = (a) => { a.sort((p, q) => p - q); return (a[(a.length - 1) >> 1] + a[a.length >> 1]) / 2; };
  const left = median(depth.slice(0, third)), right = median(depth.slice(-third));
  return Math.abs(median(depth.slice(third, -third)) - (left + right) / 2);
}

// True if ink forms four straight sides with no large gap, and reaches all four corners.
// The gap check rejects letters with feet, such as m and H. The bow and corner checks reject
// round shapes, such as O, D and 0.
function isSquareOutline(ink, w, h, b, minSupport) {
  const dx = band(b.w), dy = band(b.h), right = b.x + b.w - dx, bottom = b.y + b.h - dy;
  const solid = (x, y, rw, rh, byRow) => {
    const s = scan(ink, w, h, x, y, rw, rh, byRow);
    return s.covered >= minSupport && s.gap <= Math.max(3, Math.round(0.1 * (byRow ? rh : rw)));
  };
  const at = (x, y) => ink[y * w + x];
  const x1 = b.x + b.w - 1, y1 = b.y + b.h - 1;
  const straight = (inkAt, length, depthLimit) => bow(inkAt, length, depthLimit) <= Math.max(1, 0.04 * length);
  // Ink must come close to each corner itself: a skewed box does, a curve cuts across.
  const reach = Math.max(1, Math.round(Math.min(b.w, b.h) * 0.09));
  const inkNear = (cx, cy, sx, sy) => {
    for (let i = 0; i <= reach; i++) for (let j = 0; i + j <= reach; j++) if (at(cx + sx * i, cy + sy * j)) return true;
    return false;
  };
  return solid(b.x, b.y, b.w, dy, false) && solid(b.x, bottom, b.w, dy, false) &&
    solid(b.x, b.y, dx, b.h, true) && solid(right, b.y, dx, b.h, true) &&
    straight((i, d) => at(b.x + i, b.y + d), b.w, dy) && straight((i, d) => at(b.x + i, y1 - d), b.w, dy) &&
    straight((i, d) => at(b.x + d, b.y + i), b.h, dx) && straight((i, d) => at(x1 - d, b.y + i), b.h, dx) &&
    inkNear(b.x, b.y, 1, 1) && inkNear(x1, b.y, -1, 1) && inkNear(b.x, y1, 1, -1) && inkNear(x1, y1, -1, -1);
}

// True if two or more sides carry on past the corners, as they do in a table cell.
function linesContinue(ink, w, h, b) {
  const dx = band(b.w), dy = band(b.h);
  const reach = Math.max(4, Math.round(Math.min(b.w, b.h) * 0.25));
  const gap = 2; // skip pixels next to the corner, where a thick outline can spill over
  let count = 0;
  for (const y of [b.y, b.y + b.h - dy]) for (const x of [b.x - gap - reach, b.x + b.w + gap]) {
    if (coverage(ink, w, h, x, y, reach, dy, false) >= 0.9) count++;
  }
  for (const x of [b.x, b.x + b.w - dx]) for (const y of [b.y - gap - reach, b.y + b.h + gap]) {
    if (coverage(ink, w, h, x, y, dx, reach, true) >= 0.9) count++;
  }
  return count >= 2;
}

// Minimum run lengths to search with. Each one suits boxes with sides about 1.2 to 3.5 times as long.
function strokeScales(minSide, maxSide) {
  const scales = [];
  for (let k = Math.max(3, minSide * 0.7); k * 1.2 <= maxSide; k *= 1.7) scales.push(Math.floor(k));
  return scales;
}

// Near-vertical strokes that could be the side of a box, with gaps of up to 4 px bridged.
// Only unbroken runs of at least `run` px count, which drops most diagonal marks.
function findVerticalStrokes(ink, w, h, run) {
  const mask = new Uint8Array(w * h);
  // Looking 1 px each way keeps a slightly skewed stroke in one column. Undone below.
  const near = (x, y) => ink[y * w + x] || (x > 0 && ink[y * w + x - 1]) || (x < w - 1 && ink[y * w + x + 1]);
  for (let x = 0; x < w; x++) {
    let start = -1, prevEnd = -Infinity;
    for (let y = 0; y <= h; y++) {
      if (y < h && near(x, y)) { if (start < 0) start = y; continue; }
      if (start >= 0 && y - start >= run) {
        const from = start - prevEnd <= 4 ? prevEnd : start;
        for (let q = from; q < y; q++) mask[q * w + x] = 1;
        prevEnd = y;
      }
      start = -1;
    }
  }
  return findComponents(mask, w, h)
    .filter((c) => c.h >= run * 1.2 && c.h <= run * 3.5)
    .map((c) => ({ x: c.x + 1, y: c.y, w: Math.max(1, c.w - 2), h: c.h }));
}

function iou(a, b) {
  const inter = interArea(a, b);
  return inter / (a.w * a.h + b.w * b.h - inter);
}

// Square checkboxes, found two ways:
// 1. Isolated ink regions whose bounding box is a square outline.
// 2. Pairs of parallel vertical strokes joined at top and bottom. This finds the box itself when
//    a mark, a rule or nearby text touches it and stretches the ink region.
function findSquareCandidates(ink, w, h, o) {
  const fits = (b) => b.w >= o.minSide && b.h >= o.minSide && b.w <= o.maxSide && b.h <= o.maxSide &&
    Math.abs(b.w / b.h - 1) <= o.aspectTol;
  const boxBetween = (l, r, tol) => {
    // A mark through a corner lengthens one stroke or both. So try the longer stroke's end,
    // small trims from it, and the shorter stroke's end. Blur can also leave the side 1 px short.
    const width = r.x + r.w - l.x;
    const top = Math.min(l.y, r.y), end = Math.max(l.y + l.h, r.y + r.h);
    const tops = [Math.max(l.y, r.y)], ends = [Math.min(l.y + l.h, r.y + r.h)];
    for (let t = 0; t <= tol; t += Math.max(1, Math.floor(tol / 3))) { tops.push(top + t); ends.push(end - t); }
    tops.sort((p, q) => p - q).push(Math.max(0, top - 1));
    ends.sort((p, q) => q - p).push(Math.min(h, end + 1));
    // The 2 px outside must be mostly clear, so that the edges aren't inside a letter.
    const clear = (y) => coverage(ink, w, h, l.x, y, width, 2, false) < 0.5;
    const stops = ends.filter(clear);
    for (const y0 of tops.filter((y) => clear(y - 2))) for (const y1 of stops) {
      const b = { x: l.x, y: y0, w: width, h: y1 - y0 };
      if (fits(b) && isSquareOutline(ink, w, h, b, o.minSupport) && !linesContinue(ink, w, h, b)) return b;
    }
    return null;
  };
  const paired = [];
  for (const run of strokeScales(o.minSide, o.maxSide)) {
    const strokes = findVerticalStrokes(ink, w, h, run).sort((p, q) => p.y - q.y);
    const maxSlack = Math.max(3, Math.round(run * 3.5 * 0.4));
    let first = 0;
    for (const l of strokes) {
      const tol = Math.max(3, Math.round(l.h * 0.22));
      const slack = Math.max(3, Math.round(l.h * 0.4));
      while (strokes[first].y < l.y - maxSlack) first++;
      for (let j = first; j < strokes.length && strokes[j].y <= l.y + slack; j++) {
        const r = strokes[j];
        if (r.x <= l.x || r.y < l.y - slack || Math.abs(r.y + r.h - l.y - l.h) > slack) continue;
        // The box may be up to `slack` shorter or taller than the left stroke.
        const span = r.x + r.w - l.x;
        if (span < Math.max(o.minSide, (l.h - slack) * (1 - o.aspectTol))) continue;
        if (span > Math.min(o.maxSide, (l.h + slack) * (1 + o.aspectTol))) continue;
        const b = boxBetween(l, r, tol);
        if (b) paired.push(b);
      }
    }
  }
  // A paired box excludes ink from the mark, so it is the more exact of the two.
  const regions = findComponents(ink, w, h).filter((c) => fits(c) &&
    isSquareOutline(ink, w, h, c, o.minSupport) && paired.every((p) => iou(c, p) < 0.5));
  return paired.concat(regions);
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

// Pixels to skip on each edge: innerMargin, or more if the printed outline is thicker.
function measureInset(ink, w, b, innerMargin) {
  const side = Math.min(b.w, b.h), base = Math.round(side * innerMargin);
  const cap = Math.max(Math.round(side * 0.35), base);
  const cx = Math.floor(b.w * 0.2), cy = Math.floor(b.h * 0.2);
  const rowInk = (y) => { let n = 0; for (let x = cx; x < b.w - cx; x++) n += ink[(b.y + y) * w + b.x + x]; return n / (b.w - 2 * cx); };
  const colInk = (x) => { let n = 0; for (let y = cy; y < b.h - cy; y++) n += ink[(b.y + y) * w + b.x + x]; return n / (b.h - 2 * cy); };
  let thickest = 0;
  for (const at of [rowInk, (t) => rowInk(b.h - 1 - t), colInk, (t) => colInk(b.w - 1 - t)]) {
    let t = 0;
    while (t < cap && at(t) >= 0.5) t++;
    thickest = Math.max(thickest, t);
  }
  return Math.min(cap, Math.max(base, thickest + 1));
}

// Ink fraction inside the box, skipping inset pixels on every edge.
function innerFill(ink, gray, w, h, b, inset) {
  const x0 = b.x + inset, y0 = b.y + inset, x1 = b.x + b.w - inset, y1 = b.y + b.h - inset;
  if (x1 <= x0 || y1 <= y0) return 0;
  // The adaptive threshold hollows out large solid fills, because the local mean is itself dark.
  // So also count pixels closer to the outline's gray level than to the paper's.
  const pad = Math.max(4, Math.round(Math.min(b.w, b.h) * 0.1));
  const outline = [], around = [];
  for (let y = Math.max(0, b.y - pad); y < Math.min(h, b.y + b.h + pad); y++) {
    for (let x = Math.max(0, b.x - pad); x < Math.min(w, b.x + b.w + pad); x++) {
      const i = y * w + x;
      around.push(gray[i]);
      if (ink[i] && x >= b.x && x < b.x + b.w && y >= b.y && y < b.y + b.h) outline.push(gray[i]);
    }
  }
  const quantile = (a, q) => a.sort((p, r) => p - r)[Math.floor((a.length - 1) * q)];
  const midpoint = (quantile(outline, 0.5) + quantile(around, 0.9)) / 2;
  let n = 0;
  for (let y = y0; y < y1; y++) for (let x = x0; x < x1; x++) {
    if (ink[y * w + x] || gray[y * w + x] < midpoint) n++;
  }
  return n / ((x1 - x0) * (y1 - y0));
}

// Full pipeline on a {w, h, gray} image. Returns { results, w, h, gray }.
function detectCheckboxes(img, options) {
  const o = Object.assign({}, DEFAULTS, options || {});
  if (o.blockSize < 3 || o.blockSize % 2 === 0) throw new Error('blockSize must be an odd integer >= 3');
  const ink = adaptiveInk(img.gray, img.w, img.h, o.blockSize, o.cConst);
  const boxes = dedupe(findSquareCandidates(ink, img.w, img.h, o));
  const results = boxes.map((b) => {
    const inset = measureInset(ink, img.w, b, o.innerMargin);
    const fill = innerFill(ink, img.gray, img.w, img.h, b, inset);
    return { x: b.x, y: b.y, w: b.w, h: b.h, fillRatio: Math.round(fill * 10000) / 10000, checked: fill >= o.fillThreshold, inset };
  });
  return { results, w: img.w, h: img.h, gray: img.gray };
}

// Draws outlines on an RGB copy: green = checked, red = empty, blue = inner measurement region.
function annotateRGB(img, results) {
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
    const m = r.inset;
    rect(r.x + m, r.y + m, r.x + r.w - 1 - m, r.y + r.h - 1 - m, [0, 0, 255], 1);
  }
  return rgb;
}

// Export block. This runtime has no CommonJS "module", so tests/build_bundle.sh strips this line onward.
module.exports = {
  DEFAULTS, adaptiveInk, findComponents, isSquareOutline, linesContinue, strokeScales, findVerticalStrokes, findSquareCandidates, dedupe,
  measureInset, innerFill, detectCheckboxes, annotateRGB,
};
