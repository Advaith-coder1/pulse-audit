"""
Regression tests for boxes and marks that earlier versions got wrong. Every page is synthetic.
Runs each page through python/detector.py and, if Node.js is installed, js/cli.js.
Run: python tests/test_regressions.py   (needs opencv-python and numpy)
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile

import cv2
import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "python"))
from detector import detect_checkboxes  # noqa: E402

W, H = 850, 700


def blank():
    return np.full((H, W), 255, np.uint8)


def form(side=30, outline=2, mark="x", gap=0, label=""):
    """A grid of boxes, every other one marked. Returns the page and [(x, y, side, checked)]."""
    page, truth = blank(), []
    for row, y in enumerate(range(60, H - 130, 120)):
        for col, x in enumerate(range(60, W - 160, 200)):
            checked = (row + col) % 2 == 0
            page[y:y + side, x:x + side] = 0
            page[y + outline:y + side - outline, x + outline:x + side - outline] = 255
            if gap:
                page[y:y + outline, x + side // 2:x + side // 2 + gap] = 255
            if checked:
                draw_mark(page, x, y, side, mark)
            if label:
                cv2.putText(page, label, (x + side + 10, y + side - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.8, 0, 2, cv2.LINE_AA)
            truth.append((x, y, side, checked))
    return page, truth


def draw_mark(page, x, y, side, mark):
    def line(*points):
        pts = [(int(x + a * side), int(y + b * side)) for a, b in points]
        for p, q in zip(pts, pts[1:]):
            cv2.line(page, p, q, 0, 2)
    if mark == "x":
        line((.27, .27), (.73, .73)), line((.73, .27), (.27, .73))
    elif mark == "x past corners":
        line((-.2, -.2), (1.2, 1.2)), line((1.2, -.2), (-.2, 1.2))
    elif mark == "tick past corner":
        line((.2, .5), (.45, .8), (1.4, -.4))
    elif mark == "solid":
        page[y:y + side, x:x + side] = 0


def rotated(page, truth, degrees):
    m = cv2.getRotationMatrix2D((W / 2, H / 2), degrees, 1)
    turned = []
    for x, y, side, checked in truth:
        cx, cy = m @ [x + side / 2, y + side / 2, 1]
        turned.append((cx - side / 2, cy - side / 2, side, checked))
    return cv2.warpAffine(page, m, (W, H), borderValue=255), turned


def table():
    page = blank()
    for i in range(11):
        cv2.line(page, (50, 50 + i * 40), (450, 50 + i * 40), 0, 2)
        cv2.line(page, (50 + i * 40, 50), (50 + i * 40, 450), 0, 2)
    return page, []


def framed():
    page, truth = form()
    cv2.rectangle(page, (15, 15), (W - 15, H - 15), 0, 2)
    return page, truth


CASES = {
    "x inside": form(),
    "x past corners": form(mark="x past corners"),
    "tick past corner": form(mark="tick past corner"),
    "x past corners, 3 degree skew": rotated(*form(mark="x past corners"), 3),
    "5 degree skew": rotated(*form(), 5),
    "large letters beside boxes": form(label="Do you own"),
    "12 px boxes": form(side=12),
    "16 px boxes": form(side=16),
    "3 px gap in outline": form(gap=3),
    "solid 60 px marks": form(side=60, mark="solid"),
    "boxes inside a page border": framed(),
    "table with no checkboxes": table(),
    "blank page": (blank(), []),
}


def run_python(page, folder):
    path = os.path.join(folder, "page.png")
    cv2.imwrite(path, page)
    return [(r.x, r.y, r.w, r.h, r.checked) for r in detect_checkboxes(path)[1]]


def run_js(page, folder):
    path = os.path.join(folder, "page.pgm")
    cv2.imwrite(path, page)
    out = subprocess.run(["node", os.path.join(ROOT, "js", "cli.js"), path, "--json"],
                         capture_output=True, text=True, check=True).stdout
    return [(r["x"], r["y"], r["w"], r["h"], r["checked"]) for r in json.loads(out)["checkboxes"]]


def problems(found, truth):
    """Compare detections with truth. Centers must be within 20% of the side."""
    left, missed, wrong = list(found), 0, 0
    for x, y, side, checked in truth:
        near = [f for f in left if abs(f[0] + f[2] / 2 - x - side / 2) <= side * 0.2
                and abs(f[1] + f[3] / 2 - y - side / 2) <= side * 0.2]
        if not near:
            missed += 1
            continue
        left.remove(near[0])
        wrong += near[0][4] != checked
    return missed, wrong, len(left)


def main():
    readers = {"python": run_python}
    if shutil.which("node"):
        readers["js"] = run_js
    else:
        print("SKIP js: Node.js not found")
    failures = 0
    with tempfile.TemporaryDirectory() as folder:
        for name, (page, truth) in CASES.items():
            for reader, run in readers.items():
                missed, wrong, extra = problems(run(page, folder), truth)
                ok = not (missed or wrong or extra)
                failures += not ok
                print(f"{'ok  ' if ok else 'FAIL'} {reader:6} {name}: {len(truth)} boxes, "
                      f"{missed} missed, {wrong} wrong state, {extra} false")
    print("ALL CHECKS PASSED" if not failures else f"{failures} CHECK(S) FAILED")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
