"""
detector.py - Detect square checkboxes in an image and classify each as checked or empty.

Pipeline:
  1. Load the image and convert it to grayscale.
  2. Optional Gaussian blur to suppress scan noise.
  3. Adaptive threshold (inverted, so ink becomes white on black).
  4. Square outlines: ink along all four sides and in all four corners. Found from isolated
     ink regions, and from pairs of vertical strokes so that marks crossing the edge don't hide a box.
  5. Remove duplicate and nested boxes.
  6. Measure ink fraction inside an inner crop (outline excluded). At or above the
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


Box = Tuple[int, int, int, int]  # x, y, w, h


@dataclass
class Checkbox:
    x: int
    y: int
    w: int
    h: int
    fill_ratio: float
    checked: bool
    inset: int  # pixels skipped on each edge before measuring ink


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


def _band(side: int) -> int:
    """How far from the bounding-box edge an outline may sit, to allow for skew and thick lines."""
    return max(2, int(round(side * 0.12)))


def _longest_gap(covered: np.ndarray) -> int:
    hits = np.flatnonzero(np.concatenate(([True], covered, [True])))
    return int(np.diff(hits).max()) - 1


def _bow(side: np.ndarray) -> float:
    """How far the middle of a side bulges past its ends, in px. Skew tilts a side but doesn't bow it."""
    depth = side.argmax(axis=0)[side.any(axis=0)]
    left, middle, right = (float(np.median(part)) for part in np.array_split(depth, 3))
    return abs(middle - (left + right) / 2.0)


def is_square_outline(ink: np.ndarray, box: Box, min_support: float) -> bool:
    """True if ink forms four straight sides with no large gap, and reaches all four corners.

    The gap check rejects letters with feet, such as m and H. The bow and corner checks reject
    round shapes, such as O, D and 0.
    """
    x, y, w, h = box
    roi = ink[y:y + h, x:x + w]
    dx, dy = _band(w), _band(h)
    # Ink must come close to each corner itself: a skewed box does, a curve cuts across.
    reach = max(1, int(round(min(w, h) * 0.09)))
    near = np.add.outer(np.arange(reach + 1), np.arange(reach + 1)) <= reach
    corners = (roi, roi[:, ::-1], roi[::-1], roi[::-1, ::-1])
    if not all((c[:reach + 1, :reach + 1] * near).any() for c in corners):
        return False
    # Each side is turned so that axis 0 runs inward from the edge.
    for side in (roi[:dy], roi[::-1][:dy], roi.T[:dx], roi.T[::-1][:dx]):
        covered = side.any(axis=0)
        length = covered.size
        if covered.mean() < min_support or _longest_gap(covered) > max(3, round(0.1 * length)):
            return False
        if _bow(side) > max(1.0, 0.04 * length):
            return False
    return True


def lines_continue(ink: np.ndarray, box: Box) -> bool:
    """True if two or more sides carry on past the corners, as they do in a table cell."""
    x, y, w, h = box
    height, width = ink.shape
    dx, dy = _band(w), _band(h)
    reach = max(4, int(round(min(w, h) * 0.25)))
    gap = 2  # skip pixels next to the corner, where a thick outline can spill over
    count = 0
    for y0 in (y, y + h - dy):
        for x0 in (x - gap - reach, x + w + gap):
            if x0 >= 0 and x0 + reach <= width:
                count += ink[y0:y0 + dy, x0:x0 + reach].any(axis=0).mean() >= 0.9
    for x0 in (x, x + w - dx):
        for y0 in (y - gap - reach, y + h + gap):
            if y0 >= 0 and y0 + reach <= height:
                count += ink[y0:y0 + reach, x0:x0 + dx].any(axis=1).mean() >= 0.9
    return count >= 2


def stroke_scales(min_side: int, max_side: int) -> List[int]:
    """Minimum run lengths to search with. Each one suits boxes with sides about 1.2 to 3.5 times as long."""
    scales, k = [], max(3.0, min_side * 0.7)
    while k * 1.2 <= max_side:
        scales.append(int(k))
        k *= 1.7
    return scales


def find_vertical_strokes(ink: np.ndarray, run: int) -> List[Box]:
    """Near-vertical strokes that could be the side of a box, with gaps of up to 4 px bridged.

    Only unbroken runs of at least `run` px count, which drops most diagonal marks.
    """
    # Widening by 1 px each way keeps a slightly skewed stroke in one column. Undone below.
    mask = cv2.dilate(ink, np.ones((1, 3), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((run, 1), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 1), np.uint8))
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    return [(int(x) + 1, int(y), max(1, int(w) - 2), int(h)) for x, y, w, h, _ in stats[1:]
            if run * 1.2 <= h <= run * 3.5]


def find_square_candidates(binary: np.ndarray, min_side: int, max_side: int,
                           aspect_tol: float, min_support: float) -> List[Box]:
    """Bounding boxes that look like square checkboxes, found two ways.

    1. Isolated ink regions whose bounding box is a square outline.
    2. Pairs of parallel vertical strokes joined at top and bottom. This finds the box itself when
       a mark, a rule or nearby text touches it and stretches the ink region.
    """
    ink = (binary > 0).astype(np.uint8)

    def fits(w: int, h: int) -> bool:
        return (min_side <= w <= max_side and min_side <= h <= max_side
                and abs(w / float(h) - 1.0) <= aspect_tol)

    def box_between(left: Box, right: Box, tol: int) -> Optional[Box]:
        # A mark through a corner lengthens one stroke or both. So try the longer stroke's end,
        # small trims from it, and the shorter stroke's end. Blur can also leave the side 1 px short.
        x, width = left[0], right[0] + right[2] - left[0]
        tops, ends = (left[1], right[1]), (left[1] + left[3], right[1] + right[3])
        top, end = min(tops), max(ends)
        trims = range(0, tol + 1, max(1, tol // 3))
        starts = sorted({top + t for t in trims} | {max(tops)}) + [max(0, top - 1)]
        stops = sorted({end - t for t in trims} | {min(ends)}, reverse=True) + [min(ink.shape[0], end + 1)]
        # The 2 px outside must be mostly clear, so that the edges aren't inside a letter.
        starts = [y for y in starts if ink[max(0, y - 2):y, x:x + width].any(axis=0).mean() < 0.5]
        stops = [y for y in stops if ink[y:y + 2, x:x + width].any(axis=0).mean() < 0.5]
        for y0 in starts:
            for y1 in stops:
                box = (x, y0, width, y1 - y0)
                if fits(width, y1 - y0) and is_square_outline(ink, box, min_support) and not lines_continue(ink, box):
                    return box
        return None

    paired = []
    for run in stroke_scales(min_side, max_side):
        strokes = sorted(find_vertical_strokes(ink, run), key=lambda s: s[1])
        if not strokes:
            continue
        xs, tops, widths, heights = np.array(strokes).T
        rights, ends = xs + widths, tops + heights
        for i, left in enumerate(strokes):
            tol = max(3, int(round(left[3] * 0.22)))
            slack = max(3, int(round(left[3] * 0.4)))
            near = slice(np.searchsorted(tops, left[1] - slack), np.searchsorted(tops, left[1] + slack, side="right"))
            span = rights[near] - left[0]
            # The box may be up to `slack` shorter or taller than the left stroke.
            match = ((xs[near] > left[0]) & (span >= max(min_side, (left[3] - slack) * (1 - aspect_tol)))
                     & (span <= min(max_side, (left[3] + slack) * (1 + aspect_tol)))
                     & (np.abs(ends[near] - left[1] - left[3]) <= slack))
            for j in np.flatnonzero(match) + near.start:
                box = box_between(left, strokes[j], tol)
                if box:
                    paired.append(box)

    _, _, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    regions = []
    for x, y, w, h, _ in stats[1:]:
        box = (int(x), int(y), int(w), int(h))
        # A paired box excludes ink from the mark, so it is the more exact of the two.
        if fits(w, h) and is_square_outline(ink, box, min_support) and all(iou(box, p) < 0.5 for p in paired):
            regions.append(box)
    return paired + regions


def iou(a: Box, b: Box) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    iw = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    ih = max(0, min(ay + ah, by + bh) - max(ay, by))
    inter = iw * ih
    if inter == 0:
        return 0.0
    return inter / float(aw * ah + bw * bh - inter)


def non_max_suppression(boxes: List[Box], iou_thresh: float = 0.5, contain_thresh: float = 0.9) -> List[Box]:
    """Keep the larger of two overlapping or nested candidates. Returns boxes sorted by y, then x."""
    kept: List[Box] = []
    for box in sorted(boxes, key=lambda b: b[2] * b[3], reverse=True):
        x, y, w, h = box
        for k in kept:
            iw = min(x + w, k[0] + k[2]) - max(x, k[0])
            ih = min(y + h, k[1] + k[3]) - max(y, k[1])
            if iou(box, k) >= iou_thresh or max(0, iw) * max(0, ih) >= contain_thresh * w * h:
                break
        else:
            kept.append(box)
    kept.sort(key=lambda b: (b[1], b[0]))
    return kept


def measure_inset(ink: np.ndarray, box: Box, inner_margin: float) -> int:
    """Pixels to skip on each edge: inner_margin, or more if the printed outline is thicker."""
    x, y, w, h = box
    roi = ink[y:y + h, x:x + w]
    side = min(w, h)
    cap = max(int(round(side * 0.35)), int(round(side * inner_margin)))
    mid = roi[int(h * 0.2):h - int(h * 0.2), int(w * 0.2):w - int(w * 0.2)]
    rows = roi[:, int(w * 0.2):w - int(w * 0.2)].mean(axis=1) if mid.size else np.zeros(h)
    cols = roi[int(h * 0.2):h - int(h * 0.2)].mean(axis=0) if mid.size else np.zeros(w)
    thickest = 0
    for profile in (rows, rows[::-1], cols, cols[::-1]):
        t = 0
        while t < cap and profile[t] >= 0.5:
            t += 1
        thickest = max(thickest, t)
    return min(cap, max(int(round(side * inner_margin)), thickest + 1))


def inner_fill_ratio(ink: np.ndarray, gray: np.ndarray, box: Box, inset: int) -> float:
    """Ink fraction inside the box, skipping inset pixels on every edge."""
    x, y, w, h = box
    x0, y0, x1, y1 = x + inset, y + inset, x + w - inset, y + h - inset
    if x1 <= x0 or y1 <= y0:
        return 0.0
    # The adaptive threshold hollows out large solid fills, because the local mean is itself dark.
    # So also count pixels closer to the outline's gray level than to the paper's.
    pad = max(4, int(round(min(w, h) * 0.1)))
    around = gray[max(0, y - pad):y + h + pad, max(0, x - pad):x + w + pad]
    outline = gray[y:y + h, x:x + w][ink[y:y + h, x:x + w] > 0]
    midpoint = (float(np.median(outline)) + float(np.percentile(around, 90))) / 2.0
    marked = (ink[y0:y1, x0:x1] > 0) | (gray[y0:y1, x0:x1] < midpoint)
    return float(marked.mean())


def classify(binary: np.ndarray, gray: np.ndarray, boxes: List[Box], inner_margin: float,
             fill_threshold: float) -> List[Checkbox]:
    ink = (binary > 0).astype(np.uint8)
    out = []
    for box in boxes:
        inset = measure_inset(ink, box, inner_margin)
        ratio = inner_fill_ratio(ink, gray, box, inset)
        out.append(Checkbox(*box, round(ratio, 4), ratio >= fill_threshold, inset))
    return out


def annotate(img: np.ndarray, results: List[Checkbox], show_inner: bool = True):
    """Green = checked, red = empty, blue = inner measurement region. Each box is labeled index:fill."""
    out = img.copy()
    for i, cb in enumerate(results):
        color = (0, 200, 0) if cb.checked else (0, 0, 255)
        cv2.rectangle(out, (cb.x, cb.y), (cb.x + cb.w, cb.y + cb.h), color, 2)
        if show_inner:
            m = cb.inset
            cv2.rectangle(out, (cb.x + m, cb.y + m), (cb.x + cb.w - m, cb.y + cb.h - m), (255, 0, 0), 1)
        text_y = cb.y - 6 if cb.y - 6 > 10 else cb.y + cb.h + 14
        cv2.putText(out, f"{i}:{cb.fill_ratio:.2f}", (cb.x, text_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv2.LINE_AA)
    return out


def detect_checkboxes(image_path: str, min_side: int = 12, max_side: int = 120, block_size: int = 31,
                      c_const: float = 10.0, blur: int = 3, aspect_tol: float = 0.25,
                      min_support: float = 0.75, inner_margin: float = 0.20,
                      fill_threshold: float = 0.12, save_binary: Optional[str] = None):
    """Run the full pipeline on one image. Returns (color_image, list of Checkbox)."""
    img, gray = load_image(image_path)
    binary = binarize(gray, block_size, c_const, blur)
    if save_binary:
        cv2.imwrite(save_binary, binary)
    boxes = non_max_suppression(find_square_candidates(binary, min_side, max_side, aspect_tol, min_support))
    return img, classify(binary, gray, boxes, inner_margin, fill_threshold)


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
    p.add_argument("--min-support", type=float, default=0.75,
                   help="Fraction of each side that must have ink.")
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
    if not (0.0 < a.min_support <= 1.0):
        return "--min-support must be in (0, 1]."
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
            c_const=args.c_const, blur=args.blur, aspect_tol=args.aspect_tol, min_support=args.min_support,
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
        if not cv2.imwrite(args.output, annotate(img, results, not args.no_inner)):
            print(f"Error: could not write {args.output}", file=sys.stderr)
            return 2
        print(f"Annotated image written to {args.output}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
