import json, cv2, numpy as np, pickle
import forms as F, detector as d


def blobs(g, ink, hl, vl):
    """Compact ink blobs that stand alone, with ruled lines removed."""
    m = (ink & ~(cv2.dilate((hl | vl).astype("uint8"), np.ones((3, 3))) > 0)).astype("uint8")
    m2 = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 3), "uint8"))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m2, connectivity=8)
    out = []
    I = cv2.integral(m)
    H, W = m.shape
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if not (9 <= w <= 75 and 11 <= h <= 75) or a < 35 or not 0.35 < w / h < 2.4:
            continue
        p = 9
        x0, y0, x1, y1 = max(0, x - p), max(0, y - p // 2), min(W, x + w + p), min(H, y + h + p // 2)
        tot = I[y1, x1] - I[y0, x1] - I[y1, x0] + I[y0, x0]
        own = (m[y : y + h, x : x + w] & (lab[y : y + h, x : x + w] == i)).sum()
        if tot - own > 12:
            continue
        v = (lab[y : y + h, x : x + w] == i).astype("uint8") * 255
        s = max(w, h)
        q = np.zeros((s, s), "uint8")
        q[(s - h) // 2 : (s - h) // 2 + h, (s - w) // 2 : (s - w) // 2 + w] = v
        out.append(
            (
                (int(x), int(y), int(w), int(h)),
                np.r_[
                    cv2.resize(q, (16, 16), interpolation=cv2.INTER_AREA).ravel() / 255.0, w / h, a / (w * h)
                ],
            )
        )
    return out


def page(k):
    g = cv2.imread(f"img/{k}.png", 0)
    ink = d.binarize(g, 31, 10, 0) > 0
    hl, vl = F.lines(ink)
    return g, ink, hl, vl


if __name__ == "__main__":
    from sklearn.svm import SVC
    from sklearn.model_selection import cross_val_predict

    G = json.load(open("gt.json"))
    D = [
        k
        for k in json.load(open("split.json"))["dev"]
        if not (116 <= int(k[-3:]) <= 187 or 257 <= int(k[-3:]))
    ]
    X = []
    Y = []
    Z = []
    grp = []
    for k in D:
        g, ink, hl, vl = page(k)
        H, W = g.shape
        A = [(a["bbox"], a["content"]) for a in G[k]["selected_items"] if a["content"].strip() in ("✓", "X")]
        for (x, y, w, h), v in blobs(g, ink, hl, vl):
            cx, cy = (x + w / 2) / W, (y + h / 2) / H
            lab = 0
            for b, c in A:
                if b[0] - 0.004 < cx < b[4] + 0.004 and b[1] - 0.004 < cy < b[5] + 0.004:
                    lab = 1 if c.strip() == "✓" else 2
            X.append(v)
            Y.append(lab)
            Z.append(cv2.resize(g[max(0, y - 4) : y + h + 4, max(0, x - 4) : x + w + 4], (40, 40)))
            grp.append(k)
    X = np.array(X)
    Y = np.array(Y)
    print(np.bincount(Y))
    pickle.dump((X, Y, Z, grp), open("ticks.pkl", "wb"))
    from sklearn.model_selection import GroupKFold

    p = cross_val_predict(SVC(C=5, gamma="scale"), X, Y, cv=GroupKFold(6), groups=grp)
    print([[int(((Y == a) & (p == b)).sum()) for b in range(3)] for a in range(3)])

    def sheet(ix):
        return [Z[i] for i in ix]

    rows = []
    for s in (
        np.flatnonzero((Y == 1))[:96],
        np.flatnonzero((Y == 0) & (p == 1))[:96],
        np.flatnonzero((Y == 1) & (p != 1))[:48],
        np.flatnonzero((Y == 2) | (p == 2))[:48],
    ):
        L = sheet(s)
        L += [np.zeros((40, 40), "uint8")] * ((-len(L)) % 48 or (48 if not L else 0))
        rows += [np.hstack(L[i : i + 48]) for i in range(0, len(L), 48)] + [np.full((10, 1920), 128, "uint8")]
    cv2.imwrite("t.png", np.vstack(rows))
