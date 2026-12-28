"""Group OCR lines of a multiple-choice page into options and question stems."""

import re

SEQ = ["ABCDE", "FGHJK"]


def cols(lines, W):
    L = [l for l in lines if l[0][0] < W / 2 - 20 and l[0][2] < W * 0.62]
    R = [l for l in lines if l not in L]
    return [L, R]


def merge_rows(ls):
    """Join fragments on one baseline."""
    ls = sorted(ls, key=lambda l: (l[0][1] + l[0][3]) / 2)
    rows = []
    for b, t, s in ls:
        cy = (b[1] + b[3]) / 2
        if rows:
            r = rows[-1]
            o = min(b[3], r["b"][3]) - max(b[1], r["b"][1])
            if o > 0.55 * min(b[3] - b[1], r["b"][3] - r["b"][1]) and (
                b[0] >= r["b"][2] - 15 or b[2] <= r["b"][0] + 15
            ):
                r["p"].append((b, t))
                B = r["b"]
                r["b"] = [min(B[0], b[0]), min(B[1], b[1]), max(B[2], b[2]), max(B[3], b[3])]
                continue
        rows.append({"b": list(b), "p": [(b, t)]})
    for r in rows:
        r["p"].sort(key=lambda q: q[0][0])
        r["t"] = " ".join(t for _, t in r["p"])
    return rows


LET = re.compile(r"^\W{0,2}([A-HJK])\s?([\).])\s*(.*)$")
STEM = re.compile(r"^(\d{1,2})\s?\.\s*(\S.*)$")


def parse(lines, W, H):
    out = []
    lines = [l for l in lines if l[0][1] > 0.075 * H and l[0][3] < 0.945 * H]
    for col in cols(lines, W):
        rows = merge_rows(col)
        if not rows:
            continue
        kind = [None] * len(rows)
        for i, r in enumerate(rows):
            m = LET.match(r["t"])
            if m:
                kind[i] = (m[1], m[2], m[3])
        an = [i for i, k in enumerate(kind) if k]
        if not an:
            out += stems(rows, kind)
            continue
        # drop anchors that don't sit near the usual letter position
        xs = sorted(rows[i]["b"][0] for i in an)
        lx = xs[len(xs) // 2]
        an = [i for i in an if abs(rows[i]["b"][0] - lx) < 45]
        for i, k in enumerate(kind):
            if k and i not in an:
                kind[i] = None
        p = [k for k in (kind[i][1] for i in an)]
        punct = max(set(p), key=p.count) if p else ")"

        def fam(c):
            return SEQ[0] if c in SEQ[0] else SEQ[1]

        cr = sorted(r["b"][2] for r in rows)[int(0.95 * (len(rows) - 1))]

        def short(i):  # the row stops well before the column edge, so the next row isn't a wrapped line
            if i + 1 >= len(rows):
                return False
            word = len(rows[i + 1]["t"].split()[0]) if rows[i + 1]["t"].split() else 0
            return cr - rows[i]["b"][2] > word * 15 + 60

        def start_score(i):
            r = rows[i]
            gap = r["b"][1] - rows[i - 1]["b"][3] if i else 99
            return gap + (25 if r["b"][0] < lx + 18 else 0) + (20 if i and short(i - 1) else 0)

        def put(i, c):
            t = rows[i]["t"].strip()
            if rows[i]["b"][0] < lx + 25:
                t2 = (
                    re.sub(r"^\W*%s\s*[\).:,;]?\s*" % c, "", t) if re.match(r"^\W*%s(\W|[A-Z])" % c, t) else t
                )
                t2 = re.sub(r'^[^\w\s(\'"$√-]+\s*', "", t2)
                m = re.match(r"^[\w&@]{1,2}[\).]\s*(\S.*)$", t2)
                t = re.sub(r"^%s(?=\d)" % c, "", m[1] if m else t2)
            kind[i] = (c, punct, t)

        # fill in missing letters between anchors of one question, and at either end
        idx = [i for i, k in enumerate(kind) if k]
        for a, b in zip(idx, idx[1:]):
            ca, cb = kind[a][0], kind[b][0]
            f = fam(ca)
            if cb in f and f.index(cb) > f.index(ca) + 1:
                need = f.index(cb) - f.index(ca) - 1
                cand = [i for i in range(a + 1, b)]
                cand = sorted(sorted(cand, key=start_score)[-need:])
                for i, c in zip(cand, f[f.index(ca) + 1 :]):
                    put(i, c)
        idx = [i for i, k in enumerate(kind) if k]
        for n, i in enumerate(idx):
            c = kind[i][0]
            f = fam(c)
            first = f.index(c)
            prev_same = n > 0 and kind[idx[n - 1]][0] in f and f.index(kind[idx[n - 1]][0]) < first
            if first in (1, 2) and not prev_same:
                lo = idx[n - 1] + 1 if n else 0
                cand = [j for j in range(max(lo, i - 3 * first - 1), i)]
                q = [j for j in cand if re.search(r"[?:]\W*$|_{3}", rows[j]["t"])]
                if q:
                    cand = [j for j in cand if j > q[-1]]
                cand = sorted(sorted(cand, key=start_score)[-first:]) if cand else []
                for j, cc in zip(cand[::-1], f[:first][::-1]):
                    put(j, cc)
        idx = [i for i, k in enumerate(kind) if k]
        for n, i in enumerate(idx):
            c = kind[i][0]
            f = fam(c)
            last = f.index(c)
            nxt = idx[n + 1] if n + 1 < len(idx) else len(rows)
            nxt_same = nxt < len(rows) and kind[nxt][0] in f and f.index(kind[nxt][0]) > last
            if (
                last in (0, 1, 2)
                and not nxt_same
                and (last or n + 1 == len(idx) or kind[idx[n + 1]][0] in "AF")
            ):
                j = i + 1
                need = 3 - last
                while (
                    j < nxt
                    and need
                    and not STEM.match(rows[j]["t"])
                    and rows[j]["b"][1] - rows[j - 1]["b"][3] < 60
                ):
                    if (
                        abs(rows[j]["b"][0] - lx) < 18 or short(j - 1) and rows[j]["b"][0] < lx + 110
                    ) and rows[j]["b"][1] - rows[j - 1]["b"][3] > -12:
                        last += 1
                        put(j, f[last])
                        need -= 1
                    j += 1
        # collect blocks
        i = 0
        while i < len(rows):
            if not kind[i]:
                i += 1
                continue
            c, _, t = kind[i]
            B = list(rows[i]["b"])
            B[0] = min(B[0], lx)
            T = [t]
            j = i + 1
            last = rows[i]["b"]
            while (
                j < len(rows)
                and not kind[j]
                and rows[j]["b"][0] > lx + 22
                and rows[j]["b"][1] - last[3] < 16
                and not STEM.match(rows[j]["t"])
                and rows[j]["b"][0] < lx + 110
            ):
                b = rows[j]["b"]
                T.append(rows[j]["t"])
                B = [min(B[0], b[0]), B[1], max(B[2], b[2]), b[3]]
                last = b
                j += 1
            pc = [
                p
                for r in rows[max(0, i - 1) : j + 1]
                for p in r["p"]
                if p[0][3] > B[1] - 22 and p[0][1] < B[3] + 22
            ]
            fr = fraction(pc, lx, rows[i]["b"], c)
            if fr:
                out.append({"k": "opt", "L": c, "text": f"{c}{punct} ${fr}$", "b": B})
            else:
                out.append({"k": "opt", "L": c, "text": f"{c}{punct} " + tidy(unjunk(join(T), c)), "b": B})
            i = j
        out += stems(rows, kind)
    return out


import os, json

VOC = set(json.load(open("voc.json"))) if os.path.exists("voc.json") else set()


def unjunk(t, c):
    m = re.match(r"^([A-KXPVO])([A-Za-z][a-z]+)", t)  # a pen mark read as an extra capital
    if m and m[2].lower() in VOC and m[0].lower() not in VOC and len(m[2]) > 1:
        t = t[1:]
    return re.sub(r"^[A-KXP](?=\d)", "", t) if not re.match(r"^[A-Z]\d+[a-z]", t) else t


def tidy(t):
    t = re.sub(r"√\s*(\d+)", r"\\sqrt{\1}", t)
    t = re.sub(r"(?<=\d)\s*π", r"\\pi", t)
    t = re.sub(r"×\s*10(\d{1,2})\b", r"× 10^\1", t)
    t = t.replace("℃", "°C")
    return re.sub(r"\s*×\s*", r" \\times ", t) if "10^" in t else t


def fraction(pc, lx, row, c):
    """A numerator stacked on a denominator, beside the option letter."""
    cy = (row[1] + row[3]) / 2
    q = []
    for b, t in pc:
        t = re.sub(r"^\W*%s\s*[\).]?\s*" % c, "", t) if b[0] < lx + 25 else t
        t = t.strip()
        if (
            t
            and b[0] < lx + 260
            and not re.match(r"^\W*[A-KP]\s?[\).]", t)
            and abs((b[1] + b[3]) / 2 - cy) < 42
            and not LET.match(t)
        ):
            q.append((b, t))
    if len(q) != 2 or any(len(t) > 14 or re.search(r"[a-z]{3}", t) for _, t in q):
        return None
    q.sort(key=lambda p: p[0][1])
    (a, ta), (b, tb) = q
    if min(a[2], b[2]) - max(a[0], b[0]) <= 0 or not (a[1] + a[3]) / 2 + 7 < cy < (b[1] + b[3]) / 2 - 7:
        return None
    q = lambda t: re.sub(r"√\s*(\d+)", r"\\sqrt{\1}", t).replace("π", r"\pi")
    return r"\frac{%s}{%s}" % (q(ta), q(tb))


def join(T):
    s = T[0]
    for t in T[1:]:
        s = s[:-1] + t if re.search(r"[a-z]-$", s) else s + " " + t
    return s


def stems(rows, kind):
    out = []
    for i, r in enumerate(rows):
        m = STEM.match(r["t"])
        b = re.match(r"^[•·▪■\*]\s*\S", r["t"])
        if kind[i] or not (m and len(r["t"]) > 12 or b):
            continue
        B = list(r["b"])
        T = [r["t"]]
        j = i + 1
        while (
            j < len(rows)
            and not kind[j]
            and not STEM.match(rows[j]["t"])
            and rows[j]["b"][1] - rows[j - 1]["b"][3] < 16
            and not re.match(r"^[•·▪■\*]\s*\S", rows[j]["t"])
        ):
            q = rows[j]["b"]
            T.append(rows[j]["t"])
            B = [min(B[0], q[0]), B[1], max(B[2], q[2]), q[3]]
            j += 1
        out.append({"k": "stem" if m else "bullet", "L": "", "text": join(T), "b": B})
    return out
