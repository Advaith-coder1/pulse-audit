# A checkbox reader that shows its work, and what it cost to check it

Status: draft. Everything below is either measured in the repo's synthetic tests or marked as a reference figure supplied by the project owner. Nothing has been validated on real audit scans yet.

## What is measured here

1. Synthetic form tests. tests/memory_test.js draws a 4x4 grid of 30 px boxes with a 2 px outline, marks 6 of 16 as checked with an X, and adds a decoy rule. The JS detector finds all 16 boxes with the correct geometry and state. A blank page yields 0 detections. Output: ALL CHECKS PASSED.
2. Seeded synthetic pages. tests/viz_metrics.js regenerates the visualizer's page for seeds 1 through 20 (320 cells). The detector gets 320 of 320 right, with 0 misses and 0 unmatched boxes.
3. What these tests do not show: behavior on photographed, skewed, or noisy scans, on forms with dense print, or on the 485-page dataset. The 100 percent figure is a property of clean synthetic input, not an accuracy claim.

The Python OpenCV version has a smoke test (tests/test_fileio.py), but it was not run in this environment because Python is not installed in the sandbox. Treat the Python path as unverified until it runs.

## The pipeline

Grayscale, then an adaptive threshold that makes ink white. Connected ink regions become candidate boxes, filtered by size (12 to 120 px per side by default), aspect ratio (within 25 percent of square), and filled extent (at least 75 percent of the box enclosed by a closed outline). Duplicates and nested boxes are removed. The ink fraction is measured inside the box, inset by 20 percent of its smaller side on each edge. A fill ratio of at least 0.12 counts as checked.

Two details matter for the reader. The filled-extent check is a flood fill from the box border through non-ink pixels: a closed square outline leaves its interior unreached, while an X or a stray line does not. Thresholds are generic defaults, not tuned to any form. The JS port uses a plain box mean for the adaptive threshold, while OpenCV uses a Gaussian-weighted mean, so the two implementations will not produce identical results.

## Known failure modes

Boxes with broken outlines, heavy scan noise, or very light printing can fail the closed-outline check and be missed. A checkmark that extends past the box is measured only inside the inner crop, so it may fall below the fill threshold. The JS port reads only binary PGM and PPM, not PNG or JPG.

## Audit numbers: what they are and are not

The project owner reports a 485-page dataset with a 25 percent ground-truth error rate. Neither the dataset nor the Pulse LLM outputs are in this repo, so none of the following is measured here.

The visualizer's accuracy and error numbers come from a synthetic page with a simulated reader. The simulated reader flips each cell with probability equal to the slider value, so its accuracy is 1 minus the slider by construction. It is a parameter echo, not a result, and should not be quoted as a model's accuracy.

Any accuracy claim about the real dataset needs the labeled pages, the reader outputs, and a script that computes the metric from them. Until those exist, the honest statement is that the audit has not yet been run.

## Latency and compute economics

Reference figures supplied by the project owner: the Pulse path takes 9 ms per page at $0.000 per page, and the LLM baseline takes 2200 ms per page at $0.02 per page. The repo has no benchmark harness, so these are not reproduced here.

Arithmetic from those figures:
- Latency ratio: 2200 / 9 = 244.4, so about 244 times faster per page.
- Baseline cost for 485 pages: 485 x $0.02 = $9.70.
- Pulse cost: the $0.000 figure counts only API spend. It excludes the CPU time, hardware, and engineering time to build and maintain the reader, and it assumes no per-page API call.

Caveats before comparing these: the two paths are not measured on the same hardware or input size in this repo, the 9 ms figure is not tied to a stated machine, and a latency comparison is only meaningful if both paths do the same job, which includes the same crop, resolution, and output format. Measure both on the same pages before publishing a ratio.

## Code walkthrough

js/detector.js is the reference implementation. Start with detectCheckboxes(), which chains the stages. adaptiveInk() uses an integral image so each local mean costs constant time. findComponents() is an iterative flood fill that returns bounding boxes, and filledExtent() is the closed-outline test. dedupe() keeps the larger of overlapping candidates. annotateRGB() draws green for checked, red for empty, and blue for the inner measurement region.

tests/memory_test.js is the in-memory check and runs under js-exec after tests/build_bundle.sh concatenates the detector with the test. tests/viz_metrics.js reruns the seeded synthetic metrics.

## Reproduce

    cd pulse-audit
    sh tests/build_bundle.sh && js-exec tests/.build/memory_bundle.js   # expect ALL CHECKS PASSED
    js-exec tests/viz_metrics.js                                         # expect 320 of 320 correct
    python tests/test_fileio.py                                          # needs opencv-python, numpy; not yet run

Open visualizer/index.html in a browser. It has no dependencies. Its heuristic panel is a real run of the JS detector. Its Pulse panel is simulated and labeled as such.

## What would make this a real result

Label a sample of real scans, including the failure cases above. Run both readers on them, report accuracy with the sample size and confidence intervals, and state the error rate of the labels themselves. Time both paths on the same machine and input, and report the hardware. Only then should the comparison appear in the post.
