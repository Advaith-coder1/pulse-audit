import sys, json, os

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "python"))
import detector as d, cv2

cv2.setNumThreads(1)
S = json.load(open("split.json"))
os.makedirs("box", exist_ok=True)
L = [k for k in S["dev"] + S["test"] if not (116 <= int(k[-3:]) <= 187 or 257 <= int(k[-3:]))][
    int(sys.argv[1]) :: 2
]
for k in L:
    im, r = d.detect_checkboxes(f"img/{k}.png", max_side=70)
    json.dump([[q.x, q.y, q.w, q.h, q.fill_ratio, bool(q.checked)] for q in r], open(f"box/{k}.json", "w"))
