import json, score, full, cnn, cv2, numpy as np, sys, os


def comps(k):
    im, cs = cnn.cands(k)
    s = (im[..., 1] < 200).astype("uint8")
    s = cv2.morphologyEx(s, cv2.MORPH_OPEN, np.ones((3, 3), "uint8"))
    s = cv2.dilate(s, np.ones((9, 9), "uint8"))
    n, l, st, _ = cv2.connectedComponentsWithStats(s)
    out = []
    for c in cs:
        x0, y0, x1, y1 = c["b"]
        r = l[max(0, y0 - 6) : y1 + 7, max(0, x0 - 25) : x1 + 15]
        b = np.bincount(r.ravel(), minlength=n)
        b[0] = 0
        b[st[:, 4] < 250] = 0
        out.append(int(b.argmax()) if b.max() > 60 else -1)
    return out


def nms(p, cm, f):
    q = list(p)
    for i in range(len(p)):
        for j in range(len(p)):
            if i != j and cm[i] >= 0 and cm[i] == cm[j] and p[j] > p[i]:
                q[i] = min(q[i], p[i] * f)
    return q


if __name__ == "__main__":
    P = {}
    for f in range(3):
        a = json.load(open(f"cv{f}.json"))
        b = json.load(open(f"cv_{f}_1.json")) if os.path.exists(f"cv_{f}_1.json") else None
        if b:
            for k in a:
                P[k] = (a[k], b[k])
    C = {k: comps(k) for k in P}
    print(len(P))
    for nm, g in (
        ("a", lambda a, b: a),
        ("b", lambda a, b: b),
        ("avg", lambda a, b: [(x + y) / 2 for x, y in zip(a, b)]),
    ):
        for f in (1, 0.75, 0.55):
            best = []
            for t in (0.35, 0.42, 0.5, 0.57, 0.65):
                E = {k: full.exam(k, nms(g(*v), C[k], f), t) for k, v in P.items()}
                best.append(
                    (
                        round(score.f1(full.G, E, list(E), score.tok_a)[2], 3),
                        round(score.f1(full.G, E, list(E), score.tok_c)[2], 3),
                    )
                )
            print(nm, f, best)
