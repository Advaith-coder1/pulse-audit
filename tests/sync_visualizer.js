// Copies js/detector.js into visualizer/index.html, which must stay a single file.
// Run: node tests/sync_visualizer.js          update the copy
//      node tests/sync_visualizer.js --check  exit 1 if the copy is out of date
'use strict';
const fs = require('fs');
const path = require('path');
const root = path.join(__dirname, '..');
const page = path.join(root, 'visualizer', 'index.html');
const START = '// ---- detector: js/detector.js, export block removed ----\n';
const END = '// ---- visualizer (app code) ----\n';

const code = fs.readFileSync(path.join(root, 'js', 'detector.js'), 'utf8').split('\n// Export block.')[0];
const html = fs.readFileSync(page, 'utf8');
const from = html.indexOf(START), to = html.indexOf(END);
if (from < 0 || to < 0) throw new Error('markers not found in visualizer/index.html');
const updated = html.slice(0, from + START.length) + code + '\n' + html.slice(to);

if (process.argv.includes('--check')) {
  const same = updated === html;
  console.log(same ? 'visualizer detector is up to date' : 'visualizer detector is out of date: run node tests/sync_visualizer.js');
  process.exitCode = same ? 0 : 1;
} else {
  fs.writeFileSync(page, updated);
  console.log('visualizer/index.html updated');
}
