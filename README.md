# Pulse Audit: checkbox detector

Status: staged, not yet validated on real scans. Run the tests before relying on it.

## Goal

Detect square checkboxes in a scanned or rendered form and classify each one as checked or empty, with an annotated image and machine-readable output for auditing. Thresholds are generic defaults. They are not tuned to any particular benchmark or form, so calibrate them on your own samples.

## Architecture

Both implementations follow the same pipeline:

1. Grayscale conversion, with optional blur (Python only).
2. Adaptive threshold, inverted so ink becomes white.
3. Candidate boxes from connected ink regions (JS) or external contours (Python), filtered by size, squareness, and fill of the enclosed area.
4. Duplicate and nested-box suppression.
5. Ink fraction measured in an inner crop that excludes the printed border.
6. Fill at or above the threshold means checked.
7. Table or JSON output, plus an optional annotated image (green = checked, red = empty, blue = inner measurement region).

Layout:

- python/detector.py: OpenCV and NumPy implementation with a CLI. Requires opencv-python and numpy. Not run in the current sandbox.
- js/detector.js: dependency-free port. Works on binary PGM (P5) and PPM (P6) images only. Uses a plain box mean for thresholding, not OpenCV's Gaussian-weighted mean, so results will differ from the Python version.
- js/cli.js: command-line front end for the JS port. Requires Node.js (fs). Not run in the current sandbox.
- tests/memory_test.js: builds a synthetic 4x4 checkbox form with a decoy rule, checks detection and classification, and checks that a blank page yields zero detections. Passes in the js-exec runtime.
- tests/build_bundle.sh: concatenates detector.js and the memory test into one file for runtimes without CommonJS modules.
- tests/test_fileio.py: writes the same synthetic form as a PNG and runs the Python detector against it. Not run yet.

## Usage

Python:

    pip install opencv-python numpy
    python python/detector.py form.png
    python python/detector.py form.png -o annotated.png --json
    python python/detector.py form.png --save-binary binary.png -o annotated.png

Calibration: open binary.png and confirm box outlines appear as clean white shapes. Adjust --min-side and --max-side for box size, --block-size and --c-const for thresholding, and --inner-margin and --fill-threshold for classification.

JS (Node.js):

    node js/cli.js form.pgm -o annotated.ppm --json

JS tests (js-exec runtime):

    sh tests/build_bundle.sh && js-exec tests/.build/memory_bundle.js

Python smoke test:

    python tests/test_fileio.py

Exit codes for the CLIs: 0 on success, 2 on bad input or arguments.

## Known limitations

- Boxes with broken outlines, heavy noise, or very light printing may be missed, because the enclosed-area check needs a closed outline.
- Checkmarks that extend beyond the box are measured only inside the inner crop, so the threshold may need adjustment.
- The JS port does not read PNG or JPG files and is not numerically identical to the OpenCV version.
- Nothing here has been validated against real audit scans.

## Blog angle (for a Hacker News post)

Possible framing: a small, auditable checkbox reader that shows its work. Each decision is visible in the binary image, the inner measurement region, and the fill ratio printed beside each box. Honest points to include: the thresholds are generic defaults, the two implementations differ, and the reader is a starting point, not a validated audit tool. Any accuracy claim must come from measurements on the user's own data, and none has been made yet.
