import json, cv2, numpy as np


def feat(g, b):
    x, y, w, h = b[:4]
    P = 4
    H, W = g.shape
    a = g[max(0, y - P) : y + h + P, max(0, x - P) : x + w + P]
    if a.shape != (h + 2 * P, w + 2 * P):
        return None
    a = a.astype("float32")
    bg = np.percentile(a, 90)
    lo = np.percentile(a, 3)
    n = np.clip((bg - a) / max(bg - lo, 30), 0, 1)

    def side(m):  # rows across the frame side, outside to inside
        r = m[:, P + 1 : -P - 1]
        q = [np.quantile(r[i], 0.12) for i in range(0, P + 4)]
        i = int(np.argmax(q))
        out = r[max(0, i - 3)].mean() if i >= 1 else 1
        inn = r[min(len(r) - 1, i + 3) : i + 5].mean()
        return q[i], out, inn

    S = [side(m) for m in (n, n[::-1], n.T, n.T[::-1])]
    m = max(4, int(0.25 * min(w, h)))
    q = n[P + m : P + h - m, P + m : P + w - m]
    return [
        min(s[0] for s in S),
        max(s[1] for s in S),
        np.mean([s[1] for s in S]),
        max(s[2] for s in S),
        np.mean([s[2] for s in S]),
        float(q.mean()),
        float((q > 0.5).mean()),
        max(w, h) / min(w, h),
        (w + h) / 2,
    ]


if __name__ == "__main__":
    B = json.load(open("bd_dev.json"))
    R = []
    for k, L in B.items():
        g = cv2.imread(f"img/{k}.png", 0)
        for b in L:
            f = feat(g, b)
            if f:
                R.append((k, b, f))
    F = np.array([r[2] for r in R])
    import pickle

    pickle.dump(R, open("bf.pkl", "wb"))
    ok = (F[:, 0] > 0.35) & (F[:, 1] < 0.6) & (F[:, 3] < 0.6) & (F[:, 7] < 1.22)
    print(len(F), ok.sum())
    import random

    I = list(np.flatnonzero(ok))
    random.Random(0).shuffle(I)
    ims = []
    for i in I[:800]:
        k, b, _ = R[i]
        g = cv2.imread(f"img/{k}.png", 0)
        x, y, w, h = b[:4]
        ims.append(cv2.resize(g[max(0, y - 5) : y + h + 5, max(0, x - 5) : x + w + 5], (46, 46)))
    cv2.imwrite("z.png", np.vstack([np.hstack(ims[i : i + 40]) for i in range(0, 800, 40)]))
