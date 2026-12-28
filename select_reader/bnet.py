import json, cv2, pickle, bf, random, os, numpy as np, torch, forms as F, detector as d
from torch import nn

torch.set_num_threads(4)
P = 0.3


def crop(g, q):
    x, y, w, h = q[:4]
    p = max(3, int(P * max(w, h)))
    s = cv2.copyMakeBorder(g, p, p, p, p, cv2.BORDER_REPLICATE)[y : y + h + 2 * p, x : x + w + 2 * p]
    return cv2.resize(s, (40, 40), interpolation=cv2.INTER_AREA)


def net():
    c = lambda a, b: nn.Sequential(
        nn.Conv2d(a, b, 3, padding=1),
        nn.BatchNorm2d(b),
        nn.ReLU(),
        nn.Conv2d(b, b, 3, padding=1),
        nn.BatchNorm2d(b),
        nn.ReLU(),
        nn.MaxPool2d(2),
    )
    return nn.Sequential(c(1, 16), c(16, 32), c(32, 64), nn.Flatten(), nn.Dropout(0.3), nn.Linear(1600, 4))


def T(a):
    a = np.stack(a).astype("float32")
    lo = a.min((1, 2), keepdims=True)
    hi = np.percentile(a, 90, axis=(1, 2), keepdims=True)
    return torch.from_numpy(np.clip((hi - a) / np.maximum(hi - lo, 25), 0, 1.2)[:, None])


R = random.Random(0)


def syn(cl):
    S = 160
    im = np.full((S, S), 255, "uint8")
    s = R.randint(92, 102)
    x = (S - s) // 2 + R.randint(-3, 3)
    y = (S - s) // 2 + R.randint(-3, 3)
    h = s + R.randint(-10, 10)
    t = R.choice([3, 4, 5, 6, 8, 10, 14])
    col = R.randint(0, 110)
    # neighbours: rules, table lines and letters around the box
    for _ in range(R.choice([0, 0, 1, 1, 2])):
        o = R.choice([-1, 1])
        e = R.randint(6, 24)
        l = R.choice([3, 5, 8])
        if R.random() < 0.5:
            yy = y - e if o < 0 else y + h + e
            cv2.line(im, (0, yy), (S, yy), col, l)
        else:
            xx = x - e if o < 0 else x + s + e
            cv2.line(im, (xx, 0), (xx, S), col, l)
    if R.random() < 0.4:
        cv2.putText(
            im,
            R.choice("NYEDIae179"),
            (x + s + R.randint(8, 20), y + h),
            0,
            R.uniform(1.5, 3),
            col,
            R.randint(6, 12),
        )
    cv2.rectangle(im, (x, y), (x + s, y + h), col, t)
    j = lambda a: R.randint(-a, a)
    mk = R.randint(0, 90)
    mt = R.choice([4, 5, 7, 9, 13])
    if cl == 2:
        i = R.choice([0, 0, 6, 18, 24])
        if R.random() < 0.25:
            cv2.putText(
                im,
                R.choice("Xx"),
                (x + s // 2 - 34 + j(6), y + h // 2 + 36 + j(6)),
                R.choice([0, 2, 3]),
                R.uniform(2.6, 3.4),
                mk,
                mt + 3,
            )
        else:
            cv2.line(im, (x + i + j(5), y + i + j(5)), (x + s - i + j(5), y + h - i + j(5)), mk, mt)
            cv2.line(im, (x + s - i + j(5), y + i + j(5)), (x + i + j(5), y + h - i + j(5)), mk, mt)
    if cl == 3:
        e = R.choice([0, 0, 0, 15, 30])
        p = np.array(
            [
                (x + R.randint(12, 30), y + h * 0.5 + j(8)),
                (x + s * 0.42 + j(6), y + h * 0.82 + j(8)),
                (x + s * 0.85 + e + j(6), y + h * 0.15 - e + j(8)),
            ],
            "int32",
        )
        cv2.polylines(im, [p], False, mk, mt)
    if R.random() < 0.5:
        n = np.random.default_rng(R.randrange(10**9)).random((40, 40))
        n = cv2.resize(n, (S, S))
        im[(n > R.uniform(0.8, 0.97)) & (im < 128)] = 255
    im = cv2.warpAffine(im, cv2.getRotationMatrix2D((80, 80), R.uniform(-2, 2), 1), (S, S), borderValue=255)
    q = R.choice([16, 20, 26, 32, 40])
    im = cv2.resize(
        cv2.resize(im, (q, q), interpolation=cv2.INTER_AREA), (40, 40), interpolation=cv2.INTER_AREA
    )
    if R.random() < 0.3:
        im = cv2.GaussianBlur(im, (3, 3), 0)
    im = (
        im.astype("float32") * R.uniform(0.6, 1)
        + R.uniform(0, 40)
        + np.random.randn(40, 40) * R.choice([0, 3, 10])
    )
    return np.clip(im, 0, 255).astype("uint8")


def aug(a):
    M = cv2.getRotationMatrix2D((20, 20), R.uniform(-2, 2), R.uniform(0.93, 1.07))
    M[:, 2] += [R.uniform(-1.5, 1.5), R.uniform(-1.5, 1.5)]
    return cv2.warpAffine(a, M, (40, 40), borderMode=cv2.BORDER_REPLICATE)


def fit(X, Y, ep=6, seed=0):
    torch.manual_seed(seed)
    m = net()
    o = torch.optim.AdamW(m.parameters(), 2e-3)
    I = list(range(len(X)))
    n = len(I) // 64 * ep
    sc = torch.optim.lr_scheduler.OneCycleLR(o, 4e-3, total_steps=n + 1)
    for e in range(ep):
        R.shuffle(I)
        m.train()
        for i in range(0, len(I) - 63, 64):
            b = I[i : i + 64]
            l = nn.functional.cross_entropy(
                m(T([aug(X[j]) for j in b])), torch.tensor([Y[j] for j in b]), label_smoothing=0.03
            )
            o.zero_grad()
            l.backward()
            o.step()
            sc.step()
    m.eval()
    return m


def prob(m, X):
    with torch.no_grad():
        return torch.cat([m(T(X[i : i + 512])).softmax(1) for i in range(0, len(X), 512)]).numpy()


if __name__ == "__main__":
    RR = pickle.load(open("bf.pkl", "rb"))
    B = pickle.load(open("bneg.pkl", "rb"))
    X = list(B)
    Y = [0] * len(B)
    E = {}
    by = {}
    for k, b, f in RR:
        if f[0] > 0.25 and f[7] < 1.25:
            by.setdefault(k, []).append(b)
    pos = 0
    for k, L in by.items():
        g, _, Bx = F.load(k) if os.path.exists(f"ocr/{k}.json") else (None, None, None)
        if g is None:
            continue
        ink = d.binarize(g, 31, 10, 0) > 0
        st = F.boxes(g, ink, Bx)
        for b in st:
            X.append(crop(g, b))
            Y.append(1 if not b[5] else 2 if F.glyph(g, b) == "☒" else 3)
            pos += 1
        E[k] = [(b, crop(g, b)) for b in L]
    print("neg", len(B), "pos", pos, "cand", sum(map(len, E.values())))
    for c, n in ((1, 1200), (2, 1200), (3, 1200)):
        for _ in range(n):
            X.append(syn(c))
            Y.append(c)
    m = fit(X * 2, Y * 2, 4)
    # second round: confident letters from the form pages join the negatives
    A = [c for v in E.values() for _, c in v]
    p = prob(m, A)
    add = [A[i] for i in np.flatnonzero(p[:, 0] > 0.9)]
    print("new neg", len(add))
    R.shuffle(add)
    add = add[:5000]
    m = fit(X + X + add, Y + Y + [0] * len(add), 5)
    torch.save(m.state_dict(), "bnet.pt")
    p = prob(m, A)
    c = p.argmax(1)
    print(np.bincount(c))
    sh = []
    for q in (1, 2, 3):
        I = list(np.flatnonzero(c == q))
        I.sort(key=lambda i: p[i, q])
        I = I[:240]
        sh += [A[i] for i in I] + [np.zeros((40, 40), "uint8")] * (240 - len(I))
    I = list(np.flatnonzero(c == 0))
    I.sort(key=lambda i: p[i, 0])
    sh += [A[i] for i in I[:240]]
    cv2.imwrite("z.png", np.vstack([np.hstack(sh[i : i + 48]) for i in range(0, len(sh), 48)]))
