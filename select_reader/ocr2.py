"""Take pen strokes out of exam pages and read them again. Usage: ocr2.py part parts split"""

import sys, json, cv2, os, clean, torch, numpy as np

i, n, sp = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
torch.set_num_threads(1)
cv2.setNumThreads(1)
from rapidocr import RapidOCR

e = RapidOCR(
    params={
        "EngineConfig.onnxruntime.intra_op_num_threads": 1,
        "EngineConfig.onnxruntime.inter_op_num_threads": 1,
        "Global.log_level": "error",
        "Global.max_side_len": 2400,
    }
)
L = [k for k in json.load(open("split.json"))[sp] if 116 <= int(k[-3:]) <= 187 or 257 <= int(k[-3:])][i::n]
os.makedirs("cl", exist_ok=True)
for k in L:
    o = f"ocr2/{k}.json"
    if os.path.exists(o):
        continue
    g = cv2.imread(f"img/{k}.png", 0)
    c = np.vstack(
        [
            clean.clean(g[max(0, y - 32) : y + 512])[
                (32 if y else 0) : (32 if y else 0) + min(480, g.shape[0] - y)
            ]
            for y in range(0, g.shape[0], 480)
        ]
    )
    assert c.shape == g.shape, (c.shape, g.shape)
    cv2.imwrite(f"cl/{k}.png", c, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    r = e(cv2.cvtColor(c, 8), use_cls=False)
    json.dump(
        (
            []
            if r.boxes is None
            else [
                [
                    [
                        int(v)
                        for v in (
                            min(p[0] for p in b),
                            min(p[1] for p in b),
                            max(p[0] for p in b),
                            max(p[1] for p in b),
                        )
                    ],
                    t,
                    round(float(s), 3),
                ]
                for b, t, s in zip(r.boxes, r.txts, r.scores)
            ]
        ),
        open(o, "w"),
    )
