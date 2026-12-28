"""Combine form and exam predictions; report F1. Usage: full.py [threshold]"""

import json, os, sys, score, opts, cv2

G = json.load(open("gt.json"))
S = json.load(open("split.json"))
ex = lambda k: 116 <= int(k[-3:]) <= 187 or 257 <= int(k[-3:])


def math(o, g):
    """Reread a short option that may hold stacked fractions."""
    import mathr, re

    if o["k"] != "opt" or len(o["text"]) > 60:
        return o["text"]
    x0, y0, x1, y1 = o["b"]
    cy = int((y0 + y1) / 2)
    r = None
    for d in (0, -9, 9):
        q = g[max(0, cy + d - 46) : cy + d + 46, max(0, x0 - 6) : min(g.shape[1], max(x1 + 30, x0 + 300))]
        if q.shape[0] < 92:
            continue
        r = mathr.read(q, 30)
        if r:
            break
    return f"{o['text'][:2]} ${opts.tidy(r)}$" if r else o["text"]


CA = {}


def dress(t):
    """Write a formula option as latex."""
    import re

    m = re.match(r"^([A-K][\).]) (.*)$", t)
    if (
        not m
        or "$" in t
        or re.search(r"[A-Za-z]{3}", re.sub(r"\\[a-z]+", "", m[2]))
        or not re.search(r"[=+<>√\\]|\d\s*[a-z]\b", m[2])
    ):
        return t
    b = re.sub(
        r"\s*([=+<>]|−|(?<=[\w\)]) ?-(?= ))\s*", lambda q: " " + q[1].strip().replace("−", "-") + " ", m[2]
    ).strip()
    return f"{m[1]} ${b}$"


def exam(k, p, t, pre=None):
    if k not in CA:
        g = cv2.imread(f"cl/{k}.png", 0)
        H, W = g.shape
        c = json.load(open(f"parse/{k}.json"))
        CA[k] = (g, W, H, c, {})
    g, W, H, c, T = CA[k]
    assert len(c) == len(p), k
    f = lambda b: [b[0] / W, b[1] / H, b[2] / W, b[1] / H, b[2] / W, b[3] / H, b[0] / W, b[3] / H]
    out = []
    for i, (o, q) in enumerate(zip(c, p)):
        if q > t:
            T[i] = dress(o["text"])
            out.append({"content": T[i], "bbox": f(o["b"])})
    return out


if __name__ == "__main__":
    cv = {}
    for f in range(3):
        if os.path.exists(f"cv{f}.json"):
            cv.update(json.load(open(f"cv{f}.json")))
    P = json.load(open("form_dev.json"))
    for t in (0.25, 0.35, 0.45, 0.55, 0.65):
        E = {k: exam(k, p, t) for k, p in cv.items()}
        for n, tok in score.TOK.items():
            print(
                t,
                n,
                "exam",
                [round(v, 3) for v in score.f1(G, E, list(E), tok)],
                "all",
                [round(v, 3) for v in score.f1(G, {**E, **P}, list(E) + list(P), tok)],
            )
