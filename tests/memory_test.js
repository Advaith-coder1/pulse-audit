// In-memory test: builds a synthetic 4x4 checkbox form with a decoy rule and checks detection and classification.
const W = 360, H = 200, S = 30, OUT = 2;
const cols = [40, 120, 200, 280];
const rows = [20, 60, 100, 140];
const gray = new Uint8Array(W * H).fill(255);
const setPx = (x, y) => { if (x >= 0 && y >= 0 && x < W && y < H) gray[y * W + x] = 0; };
const stamp = (cx, cy, t) => { for (let dy = -t; dy <= t; dy++) for (let dx = -t; dx <= t; dx++) setPx(cx + dx, cy + dy); };
const thickLine = (x0, y0, x1, y1, t) => {
  const n = Math.max(Math.abs(x1 - x0), Math.abs(y1 - y0));
  for (let s = 0; s <= n; s++) stamp(Math.round(x0 + (x1 - x0) * s / n), Math.round(y0 + (y1 - y0) * s / n), t);
};
const expected = [];
rows.forEach((y, r) => cols.forEach((x, c) => {
  const checked = (r + c) % 3 === 0;
  for (let yy = y; yy < y + S; yy++) for (let xx = x; xx < x + S; xx++) {
    const onEdge = xx < x + OUT || xx >= x + S - OUT || yy < y + OUT || yy >= y + S - OUT;
    if (onEdge) setPx(xx, yy);
  }
  if (checked) {
    thickLine(x + 8, y + 8, x + S - 8, y + S - 8, 1);
    thickLine(x + S - 8, y + 8, x + 8, y + S - 8, 1);
  }
  expected.push({ x, y, w: S, h: S, checked });
}));
for (let x = 30; x < 330; x++) { setPx(x, 184); setPx(x, 185); }

const out = detectCheckboxes({ w: W, h: H, gray });
const got = out.results;
let failures = 0;
const check = (cond, msg) => { if (!cond) { failures++; console.log('FAIL: ' + msg); } else console.log('ok:   ' + msg); };
check(got.length === expected.length, 'detected ' + got.length + ' boxes, expected ' + expected.length);
const nChecked = expected.filter((e) => e.checked).length;
check(got.filter((g) => g.checked).length === nChecked, 'checked count ' + got.filter((g) => g.checked).length + ', expected ' + nChecked);
expected.forEach((e, i) => {
  const g = got[i];
  if (!g) { check(false, 'missing box ' + i); return; }
  check(g.x === e.x && g.y === e.y && g.w === e.w && g.h === e.h, 'box ' + i + ' geometry');
  check(g.checked === e.checked, 'box ' + i + ' state ' + (g.checked ? 'checked' : 'empty') + ' (fill ' + g.fillRatio + '), expected ' + (e.checked ? 'checked' : 'empty'));
});
const blank = { w: W, h: H, gray: new Uint8Array(W * H).fill(255) };
check(detectCheckboxes(blank).results.length === 0, 'blank page yields 0 detections');
console.log('\n' + (failures === 0 ? 'ALL CHECKS PASSED' : failures + ' CHECK(S) FAILED'));
if (failures && typeof process !== 'undefined') process.exitCode = 1;
