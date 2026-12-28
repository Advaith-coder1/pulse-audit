// viz_metrics.js - reproduces the visualizer's synthetic-page metrics for seeds 1..20 with js/detector.js.
// Run: node tests/viz_metrics.js   (page generation copied from visualizer/index.html; keep in sync)
'use strict';
const { detectCheckboxes } = require('../js/detector.js');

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
process.exitCode = totalOk === totalCells && totalExtra === 0 ? 0 : 1;
