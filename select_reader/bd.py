"""Find square check boxes by pairing their corners; return (x,y,w,h,ink inside,checked)."""

import cv2, numpy as np


def runs(m, rev=False):
    """Length of the ink run going right from each pixel (left when rev)."""
    a = m if not rev else m[:, ::-1]
    H, W = a.shape
    out = np.zeros((H, W), "int32")
    c = np.zeros(H, "int32")
    for x in range(W - 1, -1, -1):
        c = (c + 1) * a[:, x]
        out[:, x] = c
    return out if not rev else out[:, ::-1]


def detect(g, lo=13, hi=62, raw=False, gap=4):
    dark = cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 41, 14) > 0
    ink = dark.astype("uint8")
    hm = cv2.morphologyEx(
        cv2.dilate(ink, np.ones((3, 1), "uint8")), cv2.MORPH_CLOSE, np.ones((1, gap), "uint8")
    )
    vm = cv2.morphologyEx(
        cv2.dilate(ink, np.ones((1, 3), "uint8")), cv2.MORPH_CLOSE, np.ones((gap, 1), "uint8")
    )
    R = runs(hm)
    L = runs(hm, True)
    D = runs(vm.T).T
    U = runs(vm.T, True).T
    e = lambda m: m
    tl = (R >= lo) & (D >= lo)
    br = (L >= lo) & (U >= lo)

    # keep outer corners: nothing a step further out also qualifies
    def outer(t, dy, dx):
        s = np.zeros_like(t)
        H, W = t.shape
        s[max(0, dy) : H + min(0, dy), max(0, dx) : W + min(0, dx)] = t[
            max(0, -dy) : H + min(0, -dy), max(0, -dx) : W + min(0, -dx)
        ]
        return t & ~s

    a = np.argwhere(outer(tl, 1, 1))
    b = np.argwhere(outer(br, -1, -1))
    if len(a) == 0 or len(b) == 0:
        return [] if raw else ([], ink)
    b = b[np.argsort(b[:, 0], kind="stable")]
    ys = b[:, 0]
    C = []
    I = cv2.integral(ink)
    s = lambda x0, y0, x1, y1: int(I[y1, x1] - I[y0, x1] - I[y1, x0] + I[y0, x0])
    H, W = g.shape
    lo_i = np.searchsorted(ys, a[:, 0] + lo)
    hi_i = np.searchsorted(ys, a[:, 0] + hi)
    for (y, x), i, j in zip(a, lo_i, hi_i):
        q = b[i:j]
        if not len(q):
            continue
        h = q[:, 0] - y
        w = q[:, 1] - x
        ok = (w >= lo) & (w <= hi) & (w <= 1.45 * h) & (h <= 1.45 * w)
        if not ok.any():
            continue
        r, d = R[y, x], D[y, x]
        for Y, X in q[ok]:
            w, h = X - x, Y - y
            sup = min(r / w, d / h, L[Y, X] / w, U[Y, X] / h)
            if sup < 0.86:
                continue
            C.append((min(1, sup), x, y, X, Y))
    out = []
    # best first: full support, then larger
    detect.n = (len(a), len(b), len(C))
    C.sort(key=lambda c: (-round(c[0] * 10), -(c[3] - c[1] + c[4] - c[2])))
    if raw:
        return C
    occ = np.zeros((H, W), bool)
    for sup, x, y, X, Y in C:
        if occ[y:Y, x:X].mean() > 0.09:
            continue
        w, h = X - x, Y - y
        occ[y:Y, x:X] = True
        # sides that run on past the corners belong to a ruled table
        ex = (
            (R[y, x] > w + 7)
            + (L[Y, X] > w + 7)
            + (D[y, x] > h + 7)
            + (U[Y, X] > h + 7)
            + (L[y, X] > w + 7)
            + (R[Y, x] > w + 7)
            + (U[Y, x] > h + 7)
            + (D[y, X] > h + 7)
        )
        m = max(3, int(0.2 * min(w, h)))
        area = (w - 2 * m) * (h - 2 * m)
        f = s(x + m, y + m, X - m, Y - m) / max(area, 1)
        # ink just inside the frame: a printed box has a clean margin there unless a mark crosses it
        out.append((int(x), int(y), int(X), int(Y), float(sup), int(ex), float(f)))
    return [(x, y, X - x + 1, Y - y + 1, f, sup, ex) for x, y, X, Y, sup, ex, f in out], ink


if __name__ == "__main__":
    import json, time, sys, os
    from multiprocessing import Pool

    S = json.load(open("split.json"))
    D = [k for k in S["dev"] if os.path.exists(f"box/{k}.json")]

    def one(k):
        t = time.time()
        return k, detect(cv2.imread(f"img/{k}.png", 0))[0], time.time() - t

    A = Pool(4).map(one, D)
    print("sec", np.mean([a[2] for a in A]).round(2), max(a[2] for a in A))
    json.dump({k: b for k, b, _ in A}, open("bd_dev.json", "w"))
    for ex in range(9):
        print(
            ex,
            sum(1 for _, b, _ in A for q in b if q[6] == ex),
            sum(1 for _, b, _ in A for q in b if q[6] == ex and q[4] > 0.08),
        )
