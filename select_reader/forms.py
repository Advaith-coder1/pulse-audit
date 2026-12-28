import json, cv2, numpy as np, re, os, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "python"))
import detector as d
from cs import feats

HERE = ""


def load(k):
    g = cv2.imread(HERE + f"img/{k}.png", 0)
    O = json.load(open(HERE + f"ocr/{k}.json"))
    B = [
        (x, y, w, h, {1: "☐", 2: "☒", 3: "☑"}[c], c > 1, p)
        for x, y, w, h, p, c in json.load(open(HERE + f"box3/{k}.json"))
    ]
    return g, O, B


def boxes(g, ink, B):
    out = []
    for x, y, w, h, f, c in B:
        if w < 19 or h < 19 or abs(w / h - 1) > 0.2 or feats(ink, (x, y, w, h)) < 0.93:
            continue
        a = g[max(0, y - 6) : y + h + 6, max(0, x - 6) : x + w + 6]
        ring = np.concatenate([a[:4].ravel(), a[-4:].ravel(), a[:, :4].ravel(), a[:, -4:].ravel()])
        if (ring < 110).mean() > 0.45 or f > 0.62:
            continue
        out.append((x, y, w, h, f, c))
    return out


def lines(ink):
    i = ink.astype("uint8")
    h = cv2.morphologyEx(
        cv2.morphologyEx(cv2.dilate(i, np.ones((3, 1), "uint8")), cv2.MORPH_CLOSE, np.ones((1, 9), "uint8")),
        cv2.MORPH_OPEN,
        np.ones((1, 70), "uint8"),
    )
    v = cv2.morphologyEx(
        cv2.morphologyEx(cv2.dilate(i, np.ones((1, 3), "uint8")), cv2.MORPH_CLOSE, np.ones((5, 1), "uint8")),
        cv2.MORPH_OPEN,
        np.ones((55, 1), "uint8"),
    )
    return h > 0, v > 0


def cell(h, v, cx, cy, skip=0):
    """Nearest ruled lines around a point, or None."""
    H, W = h.shape
    cx, cy = int(cx), int(cy)

    def ray(a):
        n = np.flatnonzero(a)
        return int(n[0]) if len(n) else None

    band = lambda m, ax, lo, hi: m[max(0, lo) : hi + 1].any(0) if ax else m[:, max(0, lo) : hi + 1].any(1)
    r = band(v, 1, cy - 3, cy + 3)
    c = band(h, 0, cx - 3, cx + 3)
    L = ray(r[: max(0, cx - skip)][::-1])
    R = ray(r[cx + skip :])
    T = ray(c[: max(0, cy - skip)][::-1])
    Bm = ray(c[cy + skip :])
    ok = L is not None and T is not None and (R is not None or Bm is not None)
    return (
        cx - skip - L if L is not None else 0,
        cy - skip - T if T is not None else 0,
        cx + skip + R if R is not None else W,
        cy + skip + Bm if Bm is not None else H,
        ok,
    )


JUNK = re.compile(r"^[\W_]*$")


def clean(t):
    t = re.sub(r"[□■☐☑☒✓√口冈区凶図図⊠◻◼▢▣\uf000-\uf8ff]+", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def glyph(g, b):
    if isinstance(b[4], str):
        return b[4]
    x, y, w, h, f, c = b
    if not c:
        return "☐"
    m = max(3, int(0.2 * w))
    r = g[y + m : y + h - m, x + m : x + w - m]
    s = min(r.shape)
    r = cv2.resize(r, (20, 20))
    t = r.min() / 2 + r.max() / 2.0
    I = r < t
    D = np.eye(20, dtype=bool)
    D = cv2.dilate(D.astype("uint8"), np.ones((3, 3))) > 0
    A = D[:, ::-1]
    # an X has ink along both diagonals; a tick has one and leaves the top left clear
    return "☒" if I[:7, :7].mean() > 0.12 and I[13:, 13:].mean() > 0.1 else "☑"


TK = set("V v √ ✓ ↓ 一 / J Y ノ 丿 レ 人 ν ∨ し √ 4 1 y r ~ - √ 7 ナ \\".split())


def tidy(B):
    if len(B) >= 4:
        m = np.median([(b[2] + b[3]) / 2 for b in B if b[6] > 0.95] or [26])
        B = [
            b
            for b in B
            if 0.72 < (b[2] + b[3]) / 2 / m < 1.4 or b[6] > 0.985 and 0.5 < (b[2] + b[3]) / 2 / m < 2
        ]
    return [b for b in B if b[6] > 0.88]


def clear(ink, b):
    """A real box stands apart from its line; a letter shape has ink on both sides."""
    x, y, w, h = b[:4]
    n = max(3, int(0.22 * w))
    m = int(0.15 * h)
    l = ink[y + m : y + h - m, max(0, x - n - 3) : max(0, x - 3)]
    r = ink[y + m : y + h - m, x + w + 3 : x + w + 3 + n]
    f = [
        a.any(1).mean() if a.size and a.all(0).sum() == 0 else 0 for a in (l, r)
    ]  # full-height columns are table rules
    return not (min(f) > 0.45 or max(f) > 0.45 and b[6] < 0.97)


REC = None


def rec(g, x0, y0, x1, y1):
    """Read one short piece of a line."""
    global REC
    if REC is None:
        import logging
        from rapidocr import RapidOCR

        logging.disable(50)
        REC = RapidOCR(params={"EngineConfig.onnxruntime.intra_op_num_threads": 1})
    c = g[max(0, int(y0)) : int(y1), max(0, int(x0)) : int(x1)]
    if c.shape[0] < 8 or c.shape[1] < 8:
        return ""
    c = cv2.copyMakeBorder(c, 4, 4, 6, 6, cv2.BORDER_CONSTANT, value=int(np.percentile(c, 90)))
    r = REC(cv2.cvtColor(c, 8), use_det=False, use_cls=False, use_rec=True)
    return clean((r.txts or [""])[0])


def predict(k, dbg=False):
    g, O, B = load(k)
    H, W = g.shape
    ink = d.binarize(g, 31, 10, 0) > 0
    bx = [b for b in tidy(B) if clear(ink, b)]
    ik = ink.copy()
    for b in bx:
        ik[max(0, b[1] - 2) : b[1] + b[3] + 2, max(0, b[0] - 2) : b[0] + b[2] + 2] = False
    hl, vl = lines(ik)
    out = []
    side = np.median([b[2] for b in bx]) if bx else 26
    nb = lambda x0, y0, x1, y1: [W and x0 / W, y0 / H, x1 / W, y0 / H, x1 / W, y1 / H, x0 / W, y1 / H]
    # OCR lines, with their text cut where a box interrupts them
    items = []
    for (x0, y0, x1, y1), t, s in O:
        t0 = clean(t)
        if t0:
            items.append([x0, y0, x1, y1, t0])
    rowof = lambda b: [
        i for i in items if min(i[3], b[1] + b[3]) - max(i[1], b[1]) > 0.5 * min(b[3], i[3] - i[1])
    ]
    usedcell = set()
    # split lines that run through a box, and read the pieces again
    new = []
    for i in items:
        q = sorted(
            [
                b
                for b in bx
                if min(i[3], b[1] + b[3]) - max(i[1], b[1]) > 0.4 * min(b[3], i[3] - i[1])
                and b[0] + b[2] > i[0] + 2
                and b[0] < i[2] - 2
            ],
            key=lambda b: b[0],
        )
        if not q:
            new.append(i)
            continue
        x = i[0]
        for b in q + [None]:
            e = b[0] - 2 if b else i[2]
            if e - x > 8:
                t = rec(g, x, min(i[1], b[1] if b else i[1]), e, i[3] + 1)
                if t and not JUNK.match(t):
                    new.append([x, i[1], e, i[3], t])
            if b:
                x = b[0] + b[2] + 2
    items[:] = new
    for b in bx:
        if not b[5]:
            continue
        x, y, w, h = b[:4]
        cx, cy = x + w / 2, y + h / 2
        c = cell(hl, vl, cx, cy, int(w / 2 + 4))
        gl = glyph(g, b)
        cl = c[0] > 0
        inside = [
            i
            for i in items
            if c[0] - 4 < (i[0] + i[2]) / 2 < c[2] + 4 and c[1] - 4 < (i[1] + i[3]) / 2 < c[3] + 4
        ]
        words = [
            i
            for i in inside
            if not (len(i[4]) <= 2 and abs((i[0] + i[2]) / 2 - cx) < w and abs((i[1] + i[3]) / 2 - cy) < h)
        ]
        row = [i for i in rowof(b) if c[0] - 5 < (i[0] + i[2]) / 2 < c[2] + 5]
        if (
            not [
                i
                for i in words
                if min(i[3], y + h) - max(i[1], y) > 0.3 * h or i[1] > cy - 3 * h and i[3] < cy + 3 * h
            ]
            and cl
            and c[2] - c[0] < 0.35 * W
        ):
            bb = (
                c[:4]
                if c[4]
                else (max(c[0], x - 2 * w), max(c[1], y - h), min(c[2], x + 3 * w), min(c[3], y + 2 * h))
            )
            out.append({"content": gl, "bbox": nb(*bb), "w": "cell"})
            continue
        line = sorted(
            [q for q in bx if min(q[1] + q[3], y + h) - max(q[1], y) > 0.5 * h and c[0] - 5 < q[0] < c[2]],
            key=lambda q: q[0],
        )
        f = line[0]
        left = [i for i in row if i[2] < f[0] + 6]
        lh = np.median([i[3] - i[1] for i in row]) if row else h
        gap = f[0] - max([i[2] for i in left]) if left else None
        marks = [(q[0], q[0] + q[2], glyph(g, q)) for q in line]
        p = None
        if (
            left
            and gap < 1.8 * lh
            and len(line) > 1
            and len(re.findall("[A-Za-z]{2,}", " ".join(i[4] for i in left))) >= 1
        ):
            p = para(b, gl, c, items, bx, g, nb, W, H, marks)
        elif not left and len(line) > 1 and all(len(i[4].split()) <= 2 for i in row) and x - f[0] < 14 * w:
            p = para(b, gl, c, items, bx, g, nb, W, H, marks, f[0])
        if p and p["n"] >= 2 and (len(p["content"].split()) >= 12):
            if p["key"] not in usedcell:
                usedcell.add(p["key"])
                out.append(p)
            continue
        q = block(b, gl, c, items, bx, g, nb, left, line, W, H)
        # some forms print the label before its box: every box has text close on its left and the last has none on its right
        lg = [min([z[0] - i[2] for i in row if i[2] < z[0] + 4] or [999]) for z in line]
        end = line[-1][0] + line[-1][2]
        if (
            len(line) > 1
            and max(lg) < 0.9 * w
            and not [i for i in row if i[0] > end - 4 and i[0] < end + 4 * w]
        ):
            z = max([i for i in row if i[2] < x + 4], key=lambda i: i[2])
            q["content"] = z[4] + " " + gl
            q["bbox"] = nb(z[0], min(y, z[1]), x + w, max(y + h, z[3]))
        pre = [i for i in row if 0 <= x - i[2] < 1.6 * w and re.match(r"^\(?\w{1,2}[\).]?$", i[4])]
        if pre and not [i for i in row if i[2] < pre[-1][0] and pre[-1][0] - i[2] < 3 * w]:
            q["content"] = pre[-1][4] + " " + q["content"]
        out.append(q)
    # ticks and typed X marks with no box, matched by shape
    import ticks

    col = None
    tt = np.load(HERE + "tt.npy")
    tt = tt - tt.mean(1, keepdims=True)
    for (x, y, w, h), v in ticks.blobs(g, ink, hl, vl):
        u = v[:256] - v[:256].mean()
        c1, c2 = (tt @ u) / (np.linalg.norm(tt, axis=1) * np.linalg.norm(u) + 1e-9)
        if c1 < 0.76 and c2 < 0.8:
            if c1 < 0.25 or w < 18:
                continue
            if col is None:
                col = cv2.cvtColor(cv2.imread(HERE + f"img/{k}.png"), cv2.COLOR_BGR2HSV)
            p = col[y : y + h, x : x + w][ink[y : y + h, x : x + w]]
            if (
                np.median(p[:, 1]) < 90
                or ink[max(0, y - 40) : y + h + 40, max(0, x - 40) : x + w + 40].mean() > 0.15
            ):
                continue
            c1 = 0.8  # a tick in coloured pen, drawn less regularly
        cx, cy = x + w / 2, y + h / 2
        if any(abs(cx - q[0] - q[2] / 2) < q[2] * 0.8 and abs(cy - q[1] - q[3] / 2) < q[3] * 0.8 for q in bx):
            continue
        gl = "✓" if c1 >= 0.76 else "X"
        c = cell(hl, vl, cx, cy, int(w / 2 + 3))
        txt = lambda i: len(re.findall(r"\w", i[4])) > 1 and not (i[0] < cx < i[2] and len(i[4]) <= 2)
        inc = [i for i in items if txt(i) and c[0] - 4 < (i[0] + i[2]) / 2 < c[2] + 4 and i[1] < cy < i[3]]
        near = [i for i in inc if abs((i[0] + i[2]) / 2 - cx) < 0.25 * W]
        if c[0] > 0 and not near and (c[4] and c[2] - c[0] < 0.25 * W or c[0] > 0.3 * W):
            out.append(
                {
                    "content": gl,
                    "bbox": nb(
                        max(c[0], x - 90), max(c[1], y - 40), min(c[2], x + w + 90), min(c[3], y + h + 40)
                    ),
                    "w": "tick",
                }
            )
        elif gl == "✓" and near:
            b = (x, y, w, h, 1, True)
            out.append(para(b, gl, c, items, bx, g, nb, W, H, [(x, x + w, gl)]))
    return out


def cutleft(left, x, w):
    t = ""
    for i in left:
        s = i[4]
        if i[2] > x + w:
            s = s[: int(max(0, (x - i[0]) / (i[2] - i[0])) * len(s))]
        t += " " + s
    return t


BUL = re.compile(r"^(\W\s*[A-Z]|[·•▪■]|\(?\w{1,2}[\).]\s|\d+\s)")


def para(b, gl, c, items, bx, g, nb, W, H, marks, xs=None):
    """The whole paragraph or line that holds a mark, with the marks written into the text."""
    x, y, w, h = b[:4]
    cy = y + h / 2
    row = sorted(
        [i for i in items if i[1] - 2 < cy < i[3] + 2 and (not c or i[0] > c[0] - 5 and i[2] < c[2] + 25)],
        key=lambda i: i[0],
    )
    if not row:
        return {"content": gl, "bbox": nb(x, y, x + w, y + h), "w": "para", "key": (x, y), "n": 1}
    # last line: insert marks by position
    seg = []
    for i in row:
        ws = i[4].split()
        n = len(i[4])
        p = 0
        for q in ws:
            k = i[4].index(q, p)
            p = k + len(q)
            seg.append((i[0] + (i[2] - i[0]) * k / max(n, 1), q))
    seg += [(a - 6, m) for a, _, m in marks]
    seg.sort(key=lambda s: s[0])
    last = " ".join(s for _, s in seg)
    X0 = min([i[0] for i in row] + ([xs] if xs else []))
    Y0 = min(i[1] for i in row)
    X1 = max(max(i[2] for i in row), x + w)
    Y1 = max(i[3] for i in row)
    T = [last]
    key = (X0, Y0)
    cur = [X0, Y0]
    hh = row[0][3] - row[0][1]
    if not BUL.match(last):
        for _ in range(12):
            up = [
                i
                for i in items
                if (not c or i[0] > c[0] - 8)
                and -8 < cur[1] - i[3] < 0.75 * hh
                and abs(i[0] - X0) < 1.6 * hh
                and i[3] - i[1] < 1.7 * hh
            ]
            if not up:
                break
            u = min(up, key=lambda i: cur[1] - i[3])
            full = sorted(
                [i for i in items if min(i[3], u[3]) - max(i[1], u[1]) > 0.6 * hh and i[0] >= u[0]] or [u],
                key=lambda i: i[0],
            )
            if u[1] >= cur[1] or any(
                min(q[1] + q[3], u[3]) - max(q[1], u[1]) > 0.5 * q[3] and u[0] - 60 < q[0] for q in bx
            ):
                break
            T.insert(0, " ".join(i[4] for i in full))
            cur = [u[0], u[1]]
            X1 = max(X1, max(i[2] for i in full))
            Y0 = u[1]
            if BUL.match(u[4]):
                break
    return {"content": " ".join(T), "bbox": nb(X0, Y0, min(W, X1), Y1), "w": "para", "key": key, "n": len(T)}


def block(b, gl, c, items, bx, g, nb, left, others, W, H):
    x, y, w, h = b[:4]
    right = sorted([q for q in others if q[0] > x + w], key=lambda q: q[0])
    stop = right[0][0] if right else 10**6
    row = sorted(
        [
            i
            for i in items
            if min(i[3], y + h) - max(i[1], y) > 0.5 * min(h, i[3] - i[1])
            and i[2] > x + w
            and i[0] < stop - 5
            and (i[0] < c[2])
        ],
        key=lambda i: i[0],
    )
    lab = []
    end = x + w
    for i in row:
        t = i[4]
        if i[0] < x - 15 or i[2] > stop + 15:  # one OCR line spans the box: cut by position
            n = len(t)
            a = max(0, (x + w - i[0]) / (i[2] - i[0]))
            z = min(1, (stop - i[0]) / (i[2] - i[0]))
            t = t[int(a * n) : int(np.ceil(z * n))]
        if i[0] - end > 120 and lab:
            break
        lab.append(t.strip())
        end = i[2]
    return {"content": (gl + " " + " ".join(lab)).strip(), "bbox": nb(x, y, min(end, W), y + h), "w": "label"}


if __name__ == "__main__":
    import score

    G = json.load(open("gt.json"))
    D = [
        k
        for k in json.load(open("split.json"))["dev"]
        if os.path.exists(HERE + f"box3/{k}.json") and os.path.exists(HERE + f"ocr/{k}.json")
    ]
    from multiprocessing import Pool

    P = dict(zip(D, Pool(3).map(predict, D)))
    json.dump(P, open("form_dev.json", "w"))
    for n, t in score.TOK.items():
        print(n, [round(v, 3) for v in score.f1(G, P, D, t)])
    print("nobox", score.f1(G, P, D, score.tok_a, 9))
    for k in D:
        m = score.match(G[k]["selected_items"], P[k], score.tok_a)
        a = {i for i, _ in m}
        b = {j for _, j in m}
        fp = [(p["w"], p["content"][:40]) for i, p in enumerate(P[k]) if i not in a]
        fn = [q["content"][:60] for j, q in enumerate(G[k]["selected_items"]) if j not in b]
        if fp or fn:
            print(k[-3:], len(m), "FP", len(fp), fp[:5], "FN", len(fn), fn[:5])
