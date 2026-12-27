"""
detector.py - Detect square checkboxes in an image and classify each as checked or empty.

Pipeline:
  1. Load the image and convert it to grayscale.
  2. Optional Gaussian blur to suppress scan noise.
  3. Adaptive threshold (inverted, so ink becomes white on black).
  4. External contours, keeping bounding boxes that are square, in a size range,
     and well filled (contour area / box area).
  5. IoU-based non-maximum suppression to remove duplicate boxes.
  6. Measure ink fraction inside an inner crop (border excluded). At or above the
     threshold means checked.
  7. Print a table or JSON, and optionally write an annotated image.

All thresholds are tunable defaults, not benchmark-specific values. Calibrate on your own
scans with --save-binary and -o.

Requires: pip install opencv-python numpy
"""
import argparse
import json
import sys
from dataclasses import dataclass, asdict
from typing import List, Optional, Tuple

import cv2
import numpy as np


@dataclass
class Checkbox:
    x: int
    y: int
    w: int
    h: int
    fill_ratio: float
    checked: bool


def load_image(path: str) -> Tuple[np.ndarray, np.ndarray]:
    """Return (color_image, grayscale_image)."""
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return img, cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def binarize(gray: np.ndarray, block_size: int, c_const: float, blur: int) -> np.ndarray:
    """Ink = white (255), paper = black (0). block_size must be odd and >= 3."""
    if blur and blur > 0:
        k = blur if blur % 2 == 1 else blur + 1
        gray = cv2.GaussianBlur(gray, (k, k), 0)
    return cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, block_size, c_const
    )


def find_square_candidates(binary: np.ndarray, min_side: int, max_side: int,
                           aspect_tol: float, min_extent: float) -> List[Tuple[int, int, int, int]]:
    """Bounding boxes of contours that look like square checkboxes (RETR_EXTERNAL: one per outline)."""
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        if w == 0 or h == 0:
            continue
        if w < min_side or h < min_side or w > max_side or h > max_side:
            continue
        if abs(w / float(h) - 1.0) > aspect_tol:
            continue
        if cv2.contourArea(cnt) / float(w * h) < min_extent:
            continue
        boxes.append((x, y, w, h))
    return boxes


def iou(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    iw = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    ih = max(0, min(ay + ah, by + bh) - max(ay, by))
    inter = iw * ih
    if inter == 0:
        return 0.0
    return inter / float(aw * ah + bw * bh - inter)


def non_max_suppression(boxes: List[Tuple[int, int, int, int]], iou_thresh: float = 0.5):
    """Keep the larger of two overlapping candidates. Returns reading order."""
    kept: List[Tuple[int, int, int, int]] = []
    for box in sorted(boxes, key=lambda b: b[2] * b[3], reverse=True):
        if all(iou(box, k) < iou_thresh for k in kept):
            kept.append(box)
    kept.sort(key=lambda b: (b[1], b[0]))
    return kept


def inner_fill_ratio(binary: np.ndarray, box: Tuple[int, int, int, int], inner_margin: float) -> float:
    """Ink fraction inside the box, inset by inner_margin * smaller side on every edge."""
    x, y, w, h = box
    m = int(round(min(w, h) * inner_margin))
    x0, y0, x1, y1 = x + m, y + m, x + w - m, y + h - m
    if x1 <= x0 or y1 <= y0:
        return 0.0
    roi = binary[y0:y1, x0:x1]
    return float(np.count_nonzero(roi)) / float(roi.size) if roi.size else 0.0


def classify(binary, boxes, inner_margin: float, fill_threshold: float) -> List[Checkbox]:
    out = []
    for (x, y, w, h) in boxes:
        ratio = inner_fill_ratio(binary, (x, y, w, h), inner_margin)
        out.append(Checkbox(x, y, w, h, round(ratio, 4), ratio >= fill_threshold))
    return out


def annotate(img: np.ndarray, results: List[Checkbox], inner_margin: float, show_inner: bool = True):
    """Green = checked, red = empty, blue = inner measurement region. Each box is labeled index:fill."""
    out = img.copy()
    for i, cb in enumerate(results):
        color = (0, 200, 0) if cb.checked else (0, 0, 255)
        cv2.rectangle(out, (cb.x, cb.y), (cb.x + cb.w, cb.y + cb.h), color, 2)
        if show_inner:
            m = int(round(min(cb.w, cb.h) * inner_margin))
            cv2.rectangle(out, (cb.x + m, cb.y + m), (cb.x + cb.w - m, cb.y + cb.h - m), (255, 0, 0), 1)
        text_y = cb.y - 6 if cb.y - 6 > 10 else cb.y + cb.h + 14
        cv2.putText(out, f"{i}:{cb.fill_ratio:.2f}", (cb.x, text_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv2.LINE_AA)
    return out


def detect_checkboxes(image_path: str, min_side: int = 12, max_side: int = 120, block_size: int = 31,
                      c_const: float = 10.0, blur: int = 3, aspect_tol: float = 0.25,
                      min_extent: float = 0.75, inner_margin: float = 0.20,
                      fill_threshold: float = 0.12, save_binary: Optional[str] = None):
    """Run the full pipeline on one image. Returns (color_image, list of Checkbox)."""
    img, gray = load_image(image_path)
    binary = binarize(gray, block_size, c_const, blur)
    if save_binary:
        cv2.imwrite(save_binary, binary)
    boxes = non_max_suppression(find_square_candidates(binary, min_side, max_side, aspect_tol, min_extent))
    return img, classify(binary, boxes, inner_margin, fill_threshold)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Detect square checkboxes and classify them as checked or empty.")
    p.add_argument("image", help="Input image path (PNG, JPG, TIFF, etc.).")
    p.add_argument("-o", "--output", help="Write an annotated image here.")
    p.add_argument("--json", action="store_true", help="Print JSON instead of a table.")
    p.add_argument("--no-annotate", action="store_true", help="Skip annotation even if -o is set.")
    p.add_argument("--no-inner", action="store_true", help="Do not draw the inner measurement rectangle.")
    p.add_argument("--save-binary", help="Write the thresholded binary image (for calibration).")
    p.add_argument("--min-side", type=int, default=12)
    p.add_argument("--max-side", type=int, default=120)
    p.add_argument("--aspect-tol", type=float, default=0.25)
    p.add_argument("--min-extent", type=float, default=0.75)
    p.add_argument("--block-size", type=int, default=31, help="Odd integer >= 3.")
    p.add_argument("--c-const", type=float, default=10.0)
    p.add_argument("--blur", type=int, default=3, help="0 disables.")
    p.add_argument("--inner-margin", type=float, default=0.20)
    p.add_argument("--fill-threshold", type=float, default=0.12)
    return p


def validate_args(a: argparse.Namespace) -> Optional[str]:
    if a.block_size < 3 or a.block_size % 2 == 0:
        return "--block-size must be an odd integer >= 3."
    if a.min_side < 1 or a.max_side < a.min_side:
        return "--min-side must be >= 1 and --max-side >= --min-side."
    if not (0.0 <= a.aspect_tol <= 1.0):
        return "--aspect-tol must be in [0, 1]."
    if not (0.0 < a.min_extent <= 1.0):
        return "--min-extent must be in (0, 1]."
    if not (0.0 <= a.inner_margin < 0.5):
        return "--inner-margin must be in [0, 0.5)."
    if not (0.0 <= a.fill_threshold <= 1.0):
        return "--fill-threshold must be in [0, 1]."
    return None


def print_table(results: List[Checkbox]) -> None:
    print(f"{'idx':>4}  {'x':>5}  {'y':>5}  {'w':>4}  {'h':>4}  {'fill':>6}  state")
    for i, cb in enumerate(results):
        print(f"{i:>4}  {cb.x:>5}  {cb.y:>5}  {cb.w:>4}  {cb.h:>4}  {cb.fill_ratio:>6.3f}  "
              f"{'CHECKED' if cb.checked else 'empty'}")
    checked = sum(1 for r in results if r.checked)
    print(f"\nTotal: {len(results)}  checked: {checked}  empty: {len(results) - checked}")


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    err = validate_args(args)
    if err:
        print(f"Error: {err}", file=sys.stderr)
        return 2
    try:
        img, results = detect_checkboxes(
            args.image, min_side=args.min_side, max_side=args.max_side, block_size=args.block_size,
            c_const=args.c_const, blur=args.blur, aspect_tol=args.aspect_tol, min_extent=args.min_extent,
            inner_margin=args.inner_margin, fill_threshold=args.fill_threshold, save_binary=args.save_binary,
        )
    except FileNotFoundError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 2
    except cv2.error as e:
        print(f"OpenCV error: {e}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps({"image": args.image, "count": len(results),
                          "checked": sum(1 for r in results if r.checked),
                          "checkboxes": [asdict(r) for r in results]}, indent=2))
    else:
        print_table(results)
    if args.output and not args.no_annotate:
        if not cv2.imwrite(args.output, annotate(img, results, args.inner_margin, not args.no_inner)):
            print(f"Error: could not write {args.output}", file=sys.stderr)
            return 2
        print(f"Annotated image written to {args.output}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
