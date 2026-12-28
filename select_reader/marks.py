"""Draw pen marks on options, to give the answer model more examples."""

import cv2, numpy as np, random

ALL = False  # draw on every channel (plain colour pages)


def stroke(im, P, w, R):
    P = np.array(P, "float32")
    n = len(P)
    a = R.uniform(15, 70)
    b = min(150, a + R.choice([0, 15, 50, 80]))
    if R.random() < 0.5:
        a, b = b, a
    y0, x0 = np.maximum(P.min(0)[::-1] - 12, 0).astype(int)
    y1, x1 = P.max(0)[::-1].astype(int) + 13
    s = im[y0:y1, x0:x1]
    if s.size == 0:
        return
    L = np.full(s.shape[:2], 255, "uint8")
    gap = R.random() < 0.15
    for i in range(n - 1):
        if gap and R.random() < 0.12:
            continue
        t = i / max(n - 2, 1)
        p = P[i] - [x0, y0]
        q = P[i + 1] - [x0, y0]
        cv2.line(
            L,
            tuple(int(v) for v in p),
            tuple(int(v) for v in q),
            int(a + (b - a) * t),
            max(2, int(w * (1 + 0.35 * np.sin(6 * t + a)))),
            cv2.LINE_AA,
        )
    s[..., :1] = np.minimum(s[..., :1], L[..., None])
    if s.shape[2] == 3 and ALL:
        s[..., 1] = s[..., 2] = s[..., 0]


def curve(p, q, R, wob, n=22):
    t = np.linspace(0, 1, n)[:, None]
    d = np.cumsum(np.random.default_rng(R.randrange(1 << 30)).normal(0, 1, (n, 2)), 0)
    d -= t * d[-1]
    bow = np.sin(np.pi * t) * R.uniform(-1, 1) * wob * 2
    return np.array(p) * (1 - t) + np.array(q) * t + d * wob * 0.35 + bow * np.array([[0, 1.0]])


def draw(im, c, R, letter=True):
    x0, y0, x1, y1 = c["b"]
    w, h = x1 - x0, y1 - y0
    lw = R.choice([4, 5, 6, 7, 8, 9])
    u = R.uniform
    k = R.choice(
        [
            "tick",
            "tick",
            "x",
            "x",
            "xx",
            "under",
            "under",
            "strike",
            "strike",
            "circle",
            "circle",
            "circle",
            "box",
        ]
    )
    cy = min(y0 + 18, (y0 + y1) / 2) if R.random() < 0.6 else (y0 + y1) / 2
    lx = x0 + u(4, 26) if R.random() < 0.8 else (x0 + x1) / 2
    if k == "tick":
        s = u(22, 60)
        a = (lx - s * 0.35, cy + u(-6, 6))
        b = (lx - s * 0.05, cy + s * 0.35)
        e = (lx + s * u(0.4, 0.7), cy - s * u(0.4, 0.7))
        stroke(im, np.vstack([curve(a, b, R, 1.5, 8), curve(b, e, R, 2, 14)]), lw, R)
    elif k in ("x", "xx"):
        if k == "x":
            sx, sy = u(18, 40), u(18, 36)
            px, py = lx, cy
        else:
            sx, sy = min(w / 2, u(40, 160)), h / 2 * u(0.9, 1.6) + 6
            px, py = (x0 + x1) / 2, (y0 + y1) / 2
        for s in (1, -1):
            stroke(
                im,
                curve(
                    (px - sx + u(-4, 4), py - s * sy + u(-5, 5)),
                    (px + sx + u(-4, 4), py + s * sy + u(-5, 5)),
                    R,
                    3,
                ),
                lw,
                R,
            )
    elif k == "under":
        y = y1 + u(-3, 14)
        stroke(im, curve((x0 - u(-5, 15), y + u(-5, 5)), (x1 + u(-10, 20), y + u(-7, 7)), R, 3), lw, R)
    elif k == "strike":
        y = (y0 + y1) / 2
        stroke(im, curve((x0 - u(-8, 14), y + u(-8, 8)), (x1 + u(-12, 25), y + u(-9, 9)), R, 3), lw, R)
    elif k == "circle":
        t = np.linspace(0, 2 * np.pi * u(0.9, 1.12), 44) + u(0, 6.3)
        ax = w / 2 * u(1.02, 1.35) + 8
        ay = h / 2 * u(1.1, 1.9) + 6
        rot = u(-0.12, 0.12) * min(1, 80 / ax * 2)
        q = np.c_[
            np.cos(t) * ax * (1 + 0.06 * np.sin(t * 2 + u(0, 6))),
            np.sin(t) * ay * (1 + 0.06 * np.sin(t * 3 + u(0, 6))),
        ]
        q = q @ np.array([[np.cos(rot), np.sin(rot)], [-np.sin(rot), np.cos(rot)]])
        stroke(im, q + [(x0 + x1) / 2 + u(-6, 6), (y0 + y1) / 2 + u(-5, 5)], lw, R)
    else:
        m = u(2, 10)
        j = lambda: u(-4, 4)
        A = [(x0 - m, y0 - m), (x1 + m, y0 - m), (x1 + m, y1 + m), (x0 - m, y1 + m)]
        for i in range(4):
            stroke(
                im,
                curve(
                    (A[i][0] + j(), A[i][1] + j()), (A[(i + 1) % 4][0] + j(), A[(i + 1) % 4][1] + j()), R, 2
                ),
                lw,
                R,
            )


def markup(im, cs, y, R, p=0.45):
    """Add marks to questions that have none; return the page and the new labels."""
    im = im.copy()
    y = np.array(y, copy=True)
    last = None
    grp = []
    for i, c in enumerate(cs):  # neighbouring options in one column form a group
        if (
            grp
            and abs(cs[grp[-1][-1]]["b"][0] - c["b"][0]) < 60
            and 0 <= c["b"][1] - cs[grp[-1][-1]]["b"][1] < 220
            and c["k"] == "opt"
            and cs[grp[-1][-1]]["k"] == "opt"
            and c["L"] not in "AF"
        ):
            grp[-1].append(i)
        else:
            grp.append([i])
    for g in grp:
        if y[g].any() or any(
            abs(cs[i]["b"][1] - cs[j]["b"][3]) < 30 and y[j]
            for i in g
            for j in range(len(cs))
            if abs(cs[i]["b"][0] - cs[j]["b"][0]) < 60
        ):
            continue
        if R.random() > (p if cs[g[0]]["k"] == "opt" else 0.06):
            continue
        for i in R.sample(g, 1 if R.random() < 0.8 or len(g) < 2 else 2):
            draw(im, cs[i], R)
            y[i] = 1
    import cnn

    im[..., 1] = cnn.strokes(im[..., 0], im[..., 2])
    return im, y
