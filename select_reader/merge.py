"""Join the readings of the page as printed and of the page with pen strokes removed."""

import json, re, opts, cv2, unicodedata, sys, os

V = opts.VOC


def words(t):
    return re.findall(r"[^\W\d_]+", t)


def bad(t):
    w = words(re.sub(r"\\[a-z]+", "", t))
    b = sum(
        1 for x in w if x.lower() not in V and not (x.isupper() and len(x) < 3) and x.isascii()
    ) + 1.5 * sum(1 for x in w if not x.isascii())
    return b + 0.5 * len(re.findall(r'[^\w\s\.,;:\'"“”’‘()\-—–+=<>≤≥/$%\\{}^°?!×−√π&|•²³…]|_', t))


RANK = None


def near(p, q):
    """Both readings of a word are wrong and differ: take the commonest word one letter from either."""
    global RANK
    if RANK is None:
        from wordfreq import top_n_list

        RANK = {w: i for i, w in enumerate(top_n_list("en", 40000))}
    best = None
    for w in (q, p):
        m = re.match(r"^(\W*)([^\W\d_]{4,})(\W*)$", w)
        if not m:
            continue
        c = m[2].lower()
        L = "abcdefghijklmnopqrstuvwxyz"
        E = {c[:i] + c[i + 1 :] for i in range(len(c))} | {
            c[:i] + x + c[i + j :] for i in range(len(c)) for x in L for j in (0, 1)
        }
        for e in E:
            if e in RANK and len(e) > 3 and (best is None or RANK[e] < best[0]):
                best = (RANK[e], m[1] + (e.capitalize() if m[2][0].isupper() else e) + m[3])
    return best[1] if best else p


def vote(a, b):
    f = lambda t: re.sub(r"^(?:[^\x00-\x7F]\)|_)\s*", "", t)
    return vote_(f(a), f(b))


def vote_(a, b):
    """Pick word by word when both readings line up, otherwise the cleaner line."""
    x, y = a.split(), b.split()
    if len(x) == len(y):
        return " ".join(
            (near(p, q) if p != q and bad(p) and bad(q) else p if bad(p) <= bad(q) else q)
            for p, q in zip(x, y)
        )
    A, B = bad(a) / max(len(x), 3), bad(b) / max(len(y), 3)
    if abs(A - B) < 0.02:
        if (
            a.endswith(b)
            and len(a) - len(b) < 4
            or a[:1].islower()
            and len(x) == len(y) + 0
            and b.split()[-1:] == x[-1:]
        ):
            return b
        return a if len(x) >= len(y) else b
    return a if A < B else b


def iou(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    return (
        w * h / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w * h)
        if w > 0 and h > 0
        else 0
    )


def parse(k):
    H, W = cv2.imread(f"img/{k}.png", 0).shape
    P = [opts.parse(json.load(open(f"{d}/{k}.json")), W, H) for d in ("ocr", "ocr2")]
    A, B = P
    out = []
    used = set()
    for c in A:
        q = max(((iou(c["b"], d["b"]), j) for j, d in enumerate(B) if j not in used), default=(0, 0))
        if q[0] > 0.55:
            d = B[q[1]]
            used.add(q[1])
            e = dict(c)
            if c["k"] == d["k"] or "opt" in (c["k"], d["k"]):
                r = d if d["k"] == "opt" else c
                if c["L"] == d["L"] or c["k"] != d["k"]:
                    n = 2 if r["k"] == "opt" else 0
                    e = dict(r)
                    t = [z["text"] for z in (c, d)]
                    e["text"] = (
                        vote(*t)
                        if not n or c["k"] != d["k"]
                        else r["text"][:2] + " " + vote(t[0][2:].strip(), t[1][2:].strip())
                    )
                    if "\\frac" in t[0] + t[1]:
                        e["text"] = t[0] if "\\frac" in t[0] else t[1]
                else:
                    e = dict(d if bad(d["text"]) < bad(c["text"]) else c)
            out.append(e)
        else:
            out.append(c)
    # keep what only the cleaned page shows, unless it overlaps something already kept
    for j, d in enumerate(B):
        if j in used:
            continue
        hit = [i for i, c in enumerate(out) if iou(c["b"], d["b"]) > 0.12]
        if not hit:
            out.append(d)
        elif (
            d["k"] == "opt"
            and len(hit) == 1
            and not any(o["L"] == d["L"] and abs(o["b"][1] - d["b"][1]) < 12 for o in out)
            and iou(out[hit[0]]["b"], d["b"]) < 0.55
        ):
            out.append(d)
    out.sort(key=lambda c: (c["b"][0] > W / 2 - 20, c["b"][1]))
    return out


if __name__ == "__main__":
    os.makedirs("parse", exist_ok=True)
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    for k in json.load(open("split.json"))[sys.argv[1]][n :: 3 if len(sys.argv) > 2 else 1]:
        if 116 <= int(k[-3:]) <= 187 or 257 <= int(k[-3:]):
            P = parse(k)
            g = cv2.imread(f"cl/{k}.png", 0)
            import full
            import fixt

            g0 = cv2.imread(f"img/{k}.png", 0)
            for c in P:
                c["text"] = fixt.strip(full.math(c, g))
                if c["k"] == "opt":
                    c["text"] = fixt.numbers(c, g0, g)
            json.dump(P, open(f"parse/{k}.json", "w"))
