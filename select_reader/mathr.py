"""Read options that hold stacked fractions, piece by piece."""

import cv2, numpy as np, re, forms as F


def ext(r):
    """How far ink reaches from the bar before a blank gap."""
    e = r[0]
    for v in r[1:]:
        if v - e > 6:
            break
        e = v
    return e


def bars(b):
    """Fraction bars in a binary crop (1 = ink)."""
    H, W = b.shape
    h = cv2.morphologyEx(b, cv2.MORPH_OPEN, np.ones((1, 13), "uint8"))
    n, l, s, _ = cv2.connectedComponentsWithStats(h)
    out = []
    for x, y, w, t, a in s[1:]:
        if t > 5 or w > 260:
            continue
        up = b[max(0, y - 34) : max(0, y - 2), x : x + w]
        dn = b[y + t + 2 : y + t + 34, x : x + w]
        if up.size == 0 or dn.size == 0 or up.any(0).mean() < 0.22 or dn.any(0).mean() < 0.22:
            continue
        # an equals sign or a rule under a root has nothing, or another bar, close by
        near = (
            h[max(0, y - 11) : max(0, y - 1), x : x + w].any(0).mean() > 0.7
            or h[y + t + 1 : y + t + 11, x : x + w].any(0).mean() > 0.7
        )
        gapu = np.flatnonzero(up.any(1)[::-1])
        gapd = np.flatnonzero(dn.any(1))
        if near or gapu[0] > 13 or gapd[0] > 13 or ext(gapu) < 15 or ext(gapd) < 15:
            continue
        # the strip just beside the bar must be clear, or it is part of a letter
        side = (
            b[y - 1 : y + t + 1, max(0, x - 4) : max(0, x - 1)].any()
            or b[y - 1 : y + t + 1, x + w + 1 : x + w + 4].any()
        )
        if side:
            continue
        out.append((int(x), int(y), int(w), int(t)))
    return sorted(out)


def fix(t):
    t = (
        t.replace("−", "-")
        .replace("–", "-")
        .replace("π", r"\pi ")
        .replace("≥", r"\ge ")
        .replace("≤", r"\le ")
        .replace("×", r"\times ")
    )
    t = re.sub(r"√\s*\(?([\w,\.]+)\)?", r"\\sqrt{\1}", t)
    return t.strip()


def rd(g, b, x0, y0, x1, y1):
    r = b[max(0, y0) : y1, max(0, x0) : x1]
    ys = np.flatnonzero(r.any(1))
    xs = np.flatnonzero(r.any(0))
    if len(ys) < 4 or len(xs) < 2:
        return ""
    y0 = max(0, y0)
    x0 = max(0, x0)
    c = g[max(0, y0 + ys[0] - 4) : y0 + ys[-1] + 5, max(0, x0 + xs[0] - 5) : x0 + xs[-1] + 6]
    c = cv2.resize(c, None, fx=1.6, fy=1.6, interpolation=cv2.INTER_CUBIC)
    t = F.rec(c, 0, 0, c.shape[1], c.shape[0])
    return fix(t)


def read(g, letter_x):
    """g: grey crop around one option, its row in the middle; returns latex or None."""
    b = (g < 150).astype("uint8")
    B = [q for q in bars(b) if q[0] > letter_x]
    H = g.shape[0]
    if not B:
        return None
    # keep outer bars only
    B = [
        q
        for q in B
        if not any(
            o is not q and o[0] - 2 <= q[0] and o[0] + o[2] + 2 >= q[0] + q[2] and o[2] > q[2] for o in B
        )
    ]
    B = [q for q in B if abs(q[1] - H / 2) < 16]
    if not B:
        return None
    col = b[H // 2 - 17 : H // 2 + 18].any(0)
    x = letter_x - 14
    run = 0  # step over the option letter
    while x < B[0][0]:
        run = run + 1 if not col[x] else 0
        x += 1
        if run >= 8 and x > letter_x:
            break
    s = ""
    cy = int(np.mean([q[1] + q[3] / 2 for q in B]))
    for bx, by, w, t in B + [(g.shape[1], 0, 0, 0)]:
        if bx - x > 4:
            s += " " + rd(g, b, x, cy - 17, bx - 2, cy + 18)
        if w:
            n, d = rd(g, b, bx - 1, by - 34, bx + w + 1, by - 1), rd(
                g, b, bx - 1, by + t + 1, bx + w + 1, by + t + 35
            )
            if not n or not d:
                return None
            s += r" \frac{%s}{%s}" % (n, d)
        x = bx + w + 2
    s = re.sub(r"\s+", " ", s).strip()
    s = re.sub(
        r"^[\W]*(?=\\frac)|^[|\[(]?\s*(?=-?\s*\\frac.*\|$)",
        lambda m: r"\left(" if "|" in m[0] or "(" in m[0] else "-" if "-" in m[0] else "",
        s,
    )
    s = re.sub(r"^\|", r"\\left(", s)
    s = re.sub(r"\|$", r"\\right)", s)
    s = re.sub(r"\bV\s*(\\frac\{.*\})$", r"\\sqrt{\1}", s)
    return s
