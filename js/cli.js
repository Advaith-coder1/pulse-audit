// cli.js - command line front end for detector.js (Node.js with fs and PNM images).
// Usage: node cli.js <image.pgm|image.ppm> [-o annotated.ppm] [--json] [options]
// Not run in this sandbox (no local require or binary file writes available here).
'use strict';
const D = require('./detector.js');
const USAGE = 'Usage: node cli.js <image.pgm|ppm> [-o out.ppm] [--json] [--min-side N] [--max-side N] ' +
  '[--aspect-tol F] [--min-extent F] [--block-size N] [--c-const F] [--inner-margin F] [--fill-threshold F]';
const NUMERIC = {
  '--min-side': 'minSide', '--max-side': 'maxSide', '--aspect-tol': 'aspectTol', '--min-extent': 'minExtent',
  '--block-size': 'blockSize', '--c-const': 'cConst', '--inner-margin': 'innerMargin', '--fill-threshold': 'fillThreshold',
};
function parseArgs(argv) {
  const opts = { image: null, output: null, json: false };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === '-o' || a === '--output') opts.output = argv[++i];
    else if (a === '--json') opts.json = true;
    else if (a === '-h' || a === '--help') opts.help = true;
    else if (NUMERIC[a]) {
      const v = Number(argv[++i]);
      if (argv[i] === undefined || Number.isNaN(v)) throw new Error(a + ' needs a number');
      opts[NUMERIC[a]] = v;
    } else if (a.startsWith('-')) throw new Error('Unknown option ' + a);
    else opts.image = a;
  }
  return opts;
}
function readPNM(path) {
  // Reads binary PGM (P5) or PPM (P6, luma-converted). Requires Node's fs module.
  const fs = require('fs');
  const buf = fs.readFileSync(path);
  let pos = 0;
  const isSpace = (c) => c === 32 || c === 9 || c === 10 || c === 13;
  const token = () => {
    while (pos < buf.length) {
      if (buf[pos] === 35) { while (pos < buf.length && buf[pos] !== 10) pos++; continue; }
      if (isSpace(buf[pos])) { pos++; continue; }
      break;
    }
    let s = '';
    while (pos < buf.length && !isSpace(buf[pos])) s += String.fromCharCode(buf[pos++]);
    return s;
  };
  const magic = token();
  if (magic !== 'P5' && magic !== 'P6') throw new Error('Unsupported format "' + magic + '" (use P5 or P6)');
  const w = parseInt(token(), 10), h = parseInt(token(), 10), maxv = parseInt(token(), 10);
  pos++;
  if (!(w > 0 && h > 0) || maxv !== 255) throw new Error('Invalid PNM header');
  const ch = magic === 'P5' ? 1 : 3;
  if (pos + w * h * ch > buf.length) throw new Error('Truncated image data');
  const gray = new Uint8Array(w * h);
  for (let i = 0; i < w * h; i++) {
    if (ch === 1) gray[i] = buf[pos + i];
    else { const p = pos + i * 3; gray[i] = Math.round(0.299 * buf[p] + 0.587 * buf[p + 1] + 0.114 * buf[p + 2]); }
  }
  return { w, h, gray };
}
function writePPM(path, w, h, rgb) {
  const fs = require('fs');
  const header = Buffer.from('P6\n' + w + ' ' + h + '\n255\n', 'ascii');
  fs.writeFileSync(path, Buffer.concat([header, Buffer.from(rgb)]));
}
function main(argv) {
  let opts;
  try { opts = parseArgs(argv); } catch (e) { console.error('Error: ' + e.message + '\n' + USAGE); return 2; }
  if (opts.help || !opts.image) { console.log(USAGE); return opts.help ? 0 : 2; }
  let out;
  try { out = D.detectCheckboxes(readPNM(opts.image), opts); } catch (e) { console.error('Error: ' + e.message); return 2; }
  const r = out.results;
  const checked = r.filter((c) => c.checked).length;
  if (opts.json) {
    console.log(JSON.stringify({ image: opts.image, count: r.length, checked, checkboxes: r }, null, 2));
  } else {
    console.log('idx      x      y    w    h    fill  state');
    r.forEach((c, i) => console.log(String(i).padStart(3) + '  ' + String(c.x).padStart(5) + '  ' +
      String(c.y).padStart(5) + '  ' + String(c.w).padStart(3) + '  ' + String(c.h).padStart(3) + '  ' +
      c.fillRatio.toFixed(3) + '  ' + (c.checked ? 'CHECKED' : 'empty')));
    console.log('\nTotal: ' + r.length + '  checked: ' + checked + '  empty: ' + (r.length - checked));
  }
  if (opts.output) {
    writePPM(opts.output, out.w, out.h, D.annotateRGB(out, r, opts.innerMargin !== undefined ? opts.innerMargin : D.DEFAULTS.innerMargin));
    console.error('Annotated image written to ' + opts.output);
  }
  return 0;
}
process.exitCode = main(process.argv.slice(2));
