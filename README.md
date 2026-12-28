# Pulse Audit: checkbox detector

Status: works on synthetic forms, not yet validated on real scans. Run the tests before relying on it.

## Goal

Detect square checkboxes in a scanned or rendered form and classify each one as checked or empty, with an annotated image and machine-readable output for auditing. Thresholds are generic defaults. They are not tuned to any particular benchmark or form, so calibrate them on your own samples.

## Architecture

Both implementations follow the same pipeline:

1. Grayscale conversion, with optional blur (Python only).
2. Adaptive threshold, inverted so ink becomes white.
3. Square outlines: ink along all four sides, straight, with no large gap, and reaching all four corners. They are found two ways: from isolated ink regions, and from pairs of vertical strokes joined at top and bottom. The second way finds boxes whose mark crosses the edge.
4. Duplicate and nested-box suppression.
5. Ink fraction measured in an inner crop that excludes the printed border, however thick it is.
6. Fill at or above the threshold means checked.
7. Table or JSON output, plus an optional annotated image (green = checked, red = empty, blue = inner measurement region).

Layout:

- python/detector.py: OpenCV and NumPy implementation with a CLI. Requires opencv-python and numpy.
- js/detector.js: dependency-free port. Works on binary PGM (P5) and PPM (P6) images only. Uses a plain box mean for thresholding, not OpenCV's Gaussian-weighted mean, and doesn't blur, so results can differ from the Python version.
- js/cli.js: command-line front end for the JS port. Requires Node.js.
- visualizer/index.html: single-file demo on a synthetic page. It holds a copy of js/detector.js.
- tests/test_regressions.py: marks that cross the box edge, skew, small and broken boxes, large letters, solid marks, page borders and tables. Runs both implementations.
- tests/test_fileio.py: a 4x4 synthetic form through the Python detector.
- tests/memory_test.js: the same form through the JS detector, in memory.
- tests/build_bundle.sh: joins detector.js and the memory test into one file for runtimes without CommonJS modules.
- tests/viz_metrics.js: the visualizer's page for seeds 1 to 20.
- tests/sync_visualizer.js: copies js/detector.js into the visualizer. Run it after changing the detector.

## Usage

Python:

    pip install opencv-python numpy
    python python/detector.py form.png
    python python/detector.py form.png -o annotated.png --json
    python python/detector.py form.png --save-binary binary.png -o annotated.png

Calibration: open binary.png and confirm box outlines appear as clean white shapes. Adjust --min-side and --max-side for box size, --min-support for broken outlines, --block-size and --c-const for thresholding, and --inner-margin and --fill-threshold for classification.

JS (Node.js):

    node js/cli.js form.pgm -o annotated.ppm --json

Tests:

    python tests/test_regressions.py    # both implementations; skips JS if Node.js is missing
    python tests/test_fileio.py
    sh tests/build_bundle.sh && node tests/.build/memory_bundle.js
    node tests/viz_metrics.js
    node tests/sync_visualizer.js --check

Exit codes for the CLIs: 0 on success, 2 on bad input or arguments.

## Known limitations

- Nothing here has been validated against real scans. All tests use synthetic pages.
- Some printed letters are still mistaken for boxes, mostly small or bold ones such as m, n and H. If your boxes are larger than your text, raise --min-side.
- Boxes with gaps in the outline wider than about 10 percent of a side (3 px at minimum) are missed.
- A heavy mark that hides a corner or a whole side can still hide the box.
- Boxes that share an edge with a neighbor, or sit in a table grid as cells, are skipped on purpose, because they look the same as table cells.
- Only square boxes are detected. Radio buttons and circled answers are not.
- A thin mark in a large box can fall below the fill threshold. Lower --fill-threshold for those forms.
- It reports where a box is and whether it is checked. It does not read the label beside it.
- The JS port does not read PNG or JPG files and is not numerically identical to the OpenCV version.

## Blog angle (for a Hacker News post)

Possible framing: a small, auditable checkbox reader that shows its work. Each decision is visible in the binary image, the inner measurement region, and the fill ratio printed beside each box. Honest points to include: the thresholds are generic defaults, the two implementations differ, and the reader is a starting point, not a validated audit tool. Any accuracy claim must come from measurements on real, labeled pages, and none has been made yet.
