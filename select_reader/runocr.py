import sys, json, cv2, os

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
S = json.load(open("split.json"))
L = (S["dev"] + S["test"])[int(sys.argv[1]) :: 4]
for k in L:
    o = f"ocr/{k}.json"
    if os.path.exists(o):
        continue
    r = e(cv2.imread(f"img/{k}.png"), use_cls=False)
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
