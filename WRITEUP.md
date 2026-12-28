# A checkbox reader that shows its work

Status: draft. The results below come from the repo's synthetic tests. Nothing has been validated on real scans yet.

## What is measured here

1. Regression pages. tests/test_regressions.py runs 13 synthetic pages through both implementations: marks inside the box, marks that cross its edge, up to 5 degrees of skew, 12 and 16 px boxes, a 3 px gap in the outline, solid marks, large letters beside the boxes, a page border, a table with no checkboxes, and a blank page. Both find every box with the right state and report no false boxes.
2. Synthetic form. tests/memory_test.js (JS) and tests/test_fileio.py (Python) draw a 4x4 grid of 30 px boxes, 6 of 16 marked with an X, plus a decoy rule. Both find all 16 boxes with the right state.
3. Seeded pages. tests/viz_metrics.js regenerates the visualizer's page for seeds 1 through 20 (320 cells). The JS detector gets 320 of 320 right, with 0 misses and 0 unmatched boxes.

These tests do not show how the detector behaves on real scans, on photographs, or on forms with dense print. A perfect score on clean synthetic pages is not an accuracy claim.

## The pipeline

Grayscale, then an adaptive threshold that makes ink white. Python also applies a light blur first. Next, the detector looks for square outlines from 12 to 120 px per side, within 25 percent of square. An outline must have ink along at least 75 percent of each side with no large gap, its sides must be straight, and ink must come close to all four corners. Those last checks are what reject most letters: O and D are curved, and m and H have open sides.

Outlines are found two ways. The simple one takes each isolated ink region and tests its bounding box. That fails when a tick runs past the edge, because the region then includes the tick. So the detector also pairs up parallel vertical strokes and tests the box between them, ignoring whatever else is attached. Boxes whose lines carry on past the corners are treated as table cells and skipped.

Duplicates and nested boxes are removed. The ink fraction is measured inside the box, inset by 20 percent of its smaller side, or by more if the printed outline is thicker. A fill ratio of at least 0.12 counts as checked. Pixels closer to the outline's gray than to the paper's also count as ink, because an adaptive threshold hollows out large solid marks.

Thresholds are generic defaults, not tuned to any real form. The JS port uses a plain box mean for the adaptive threshold, while OpenCV uses a Gaussian-weighted mean, so the two implementations will not produce identical results.

## Known failure modes

Some small or bold printed letters are still taken for boxes. Outlines with wide gaps, marks that hide a corner or a whole side, and boxes that share an edge with a neighbor are missed. The README has the full list.

## What the visualizer shows

The detector panel is a real run of js/detector.js on a synthetic page. The simulated reader is not a model: it flips each answer with the probability set by its slider, so its accuracy only echoes that setting. The noisy labels work the same way, and show how label errors move a reader's score. None of these numbers should be quoted as a model's accuracy.

## Claims removed until there is evidence

Earlier drafts quoted figures that nothing in this repo supports. Don't publish them without the evidence listed here.

- A 25 percent label error rate in a 485-page dataset. This needs the dataset's name, a random sample of its labels checked by hand, and a list of each error found, so that others can check it.
- 9 ms per page for this reader, against 2200 ms and $0.02 per page for an LLM. This needs both readers timed on the same pages, with the hardware, image size, model and price stated. They must also do the same job.

## Code walkthrough

js/detector.js is the easiest to read, and python/detector.py follows the same steps. Start with detectCheckboxes(), which chains the stages. adaptiveInk() uses an integral image so each local mean costs constant time. findSquareCandidates() finds outlines both ways, isSquareOutline() is the test each one must pass, and linesContinue() spots table cells. dedupe() keeps the larger of overlapping candidates. measureInset() and innerFill() decide whether a box is checked. annotateRGB() draws green for checked, red for empty, and blue for the inner measurement region.

## Reproduce

    pip install opencv-python numpy
    python tests/test_regressions.py                                  # expect ALL CHECKS PASSED
    python tests/test_fileio.py                                       # expect PASS
    sh tests/build_bundle.sh && node tests/.build/memory_bundle.js    # expect ALL CHECKS PASSED
    node tests/viz_metrics.js                                         # expect 320 of 320 correct

Open visualizer/index.html in a browser. It has no dependencies.

## What would make this a real result

Label a sample of real scans, including the failure cases above. Run each reader on them, report accuracy with the sample size and confidence intervals, and state the error rate of the labels themselves. Time each reader on the same machine and input, and report the hardware. Only then should a comparison appear in the post.
