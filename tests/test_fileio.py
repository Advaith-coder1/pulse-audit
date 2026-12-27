"""
Smoke test for python/detector.py. Builds the same synthetic 4x4 form as tests/memory_test.js,
writes it as PNG, runs the OpenCV pipeline, and checks counts and states.
Run: python tests/test_fileio.py   (needs opencv-python and numpy)
"""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
from detector import detect_checkboxes  # noqa: E402

W, H, S, OUT = 360, 200, 30, 2
COLS, ROWS = [40, 120, 200, 280], [20, 60, 100, 140]
img = np.full((H, W), 255, np.uint8)
expected = []
for r, y in enumerate(ROWS):
    for c, x in enumerate(COLS):
        checked = (r + c) % 3 == 0
        img[y:y + S, x:x + S] = 255
        img[y:y + OUT, x:x + S] = 0
        img[y + S - OUT:y + S, x:x + S] = 0
        img[y:y + S, x:x + OUT] = 0
        img[y:y + S, x + S - OUT:x + S] = 0
        if checked:
            cv2.line(img, (x + 8, y + 8), (x + S - 8, y + S - 8), 0, 2)
            cv2.line(img, (x + S - 8, y + 8), (x + 8, y + S - 8), 0, 2)
        expected.append(checked)
img[184:186, 30:330] = 0  # decoy rule, must be rejected
path = os.path.join(os.path.dirname(__file__), "synthetic_form.png")
cv2.imwrite(path, img)

_, results = detect_checkboxes(path)
ok = True
ok &= len(results) == len(expected)
ok &= sum(r.checked for r in results) == sum(expected)
for i, cb in enumerate(results):
    ok &= cb.checked == expected[i]
print("PASS" if ok else "FAIL", f"detected={len(results)} checked={sum(r.checked for r in results)}")
sys.exit(0 if ok else 1)
