"""Last clean-up of short options: strip leftovers of the pen, and reread numbers."""

import re, mathr, collections


def strip(t):
    m = re.match(r"^([A-K][\).]) (.*)$", t)
    if not m:
        return t
    b = re.sub(r"^\s*[.,;:_|]\s*(?=\S)", "", m[2])
    q = re.search(r"\(\s*([-−]?\s*[O\d]+)\s*[,，]\s*([-−]?\s*[O\d]+)\s*\)?$", b)
    if q and len(b) < 16:
        b = "(%s, %s)" % tuple(re.sub(r"\s", "", v).replace("O", "0").replace("−", "-") for v in q.groups())
    if re.match(r"^[^\w(]*\)\s*\d", b):
        b = re.sub(r"^[^\w(]*\)\s*", "", b)
    b = re.sub(r"(\\times|×)\s*10[¹1](\d)(?!\d)", r"\\times 10^{1\2}", b)
    return m[1] + " " + b


NUM = re.compile(r"^[-−]?[\d,.]+%?$")


def numbers(o, g0, g1):
    """Vote over readings of a purely numeric option."""
    m = re.match(r"^([A-K][\).]) (.*)$", o["text"])
    if (
        not m
        or len(m[2]) > 9
        or not (re.search(r"\d", m[2]) or len(m[2]) < 3)
        or re.search(r"[A-Za-z]{2}|\$", m[2])
    ):
        return o["text"]
    x0, y0, x1, y1 = o["b"]
    cy = (y0 + y1) // 2
    R = collections.Counter()
    if NUM.match(m[2]):
        R[m[2]] += 1.1
    for g in (g1, g0):
        for dy, sx in ((19, 38), (16, 42)):
            b = (g < 150).astype("uint8")
            t = (
                mathr.rd(g, b, x0 + sx, cy - dy, max(x1 + 8, x0 + 90), cy + dy)
                .replace(" ", "")
                .replace("O", "0")
                .strip(".:;)")
            )
            if NUM.match(t):
                R[t] += 1.0 if g is g1 else 0.9
    return m[1] + " " + R.most_common(1)[0][0] if R else o["text"]
