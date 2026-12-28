"""Selection F1, rebuilt from the rules on the PulseBench-Select dataset card."""

import re, unicodedata, collections

SYM = "☐☑☒✓✔✗✘◯○●"


def tok_a(s):  # words and marks
    return re.findall(r"\w+|[%s]" % SYM, unicodedata.normalize("NFKC", s).lower())


def tok_b(s):  # plain whitespace split
    return unicodedata.normalize("NFKC", s).lower().split()


def tok_c(s):  # words only; marks count only if there are no words
    w = re.findall(r"\w+", unicodedata.normalize("NFKC", s).lower())
    return w or ["<mark>" if c in "☑☒✓✔✗✘" else c for c in s if c in SYM] or s.split()


TOK = {"words+marks": tok_a, "whitespace": tok_b, "words, any mark": tok_c}


def ov(a, b, multi=False):
    if multi:
        A, B = collections.Counter(a), collections.Counter(b)
        return sum((A & B).values()) / max(len(a), len(b), 1)
    A, B = set(a), set(b)
    return len(A & B) / max(len(A), len(B), 1)


def cen(b):
    return (sum(b[0::2]) / 4, sum(b[1::2]) / 4)


def match(gt, pred, tok, cmax=0.35):
    G = [(tok(g["content"]), cen(g["bbox"]) if g.get("bbox") else None) for g in gt]
    used = set()
    M = []
    for i, p in enumerate(pred):
        t = tok(p["content"])
        c = cen(p["bbox"])
        best = None
        for j, (gt_, gc) in enumerate(G):
            if j in used:
                continue
            o = ov(gt_, t)
            if o < 0.8:
                continue
            d = ((c[0] - gc[0]) ** 2 + (c[1] - gc[1]) ** 2) ** 0.5 if gc else 0
            if d > cmax:
                continue
            if best is None or (o, -d) > best[0]:
                best = ((o, -d), j)
        if best:
            used.add(best[1])
            M.append((i, best[1]))
    return M


def f1(GT, P, ids, tok, cmax=0.35):
    tp = np_ = ng = 0
    for k in ids:
        tp += len(match(GT[k]["selected_items"], P.get(k, []), tok, cmax))
        np_ += len(P.get(k, []))
        ng += len(GT[k]["selected_items"])
    p = tp / max(np_, 1)
    r = tp / max(ng, 1)
    return p, r, 2 * p * r / max(p + r, 1e-9)
