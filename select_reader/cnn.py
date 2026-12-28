import json, os, sys, cv2, numpy as np, torch, timm, opts, random, time

torch.set_num_threads(4)
G = json.load(open("gt.json"))
S = json.load(open("split.json"))
ex = lambda k: 116 <= int(k[-3:]) <= 187 or 257 <= int(k[-3:])
CW, CH = 320, 160


def strokes(g, c):
    """Pen strokes as dark ink on white: what the page has and the cleaned page lacks."""
    s = cv2.subtract(c, g)
    s = cv2.morphologyEx(s, cv2.MORPH_CLOSE, np.ones((5, 5), "uint8"))
    s[: int(0.075 * g.shape[0])] = 0
    s[int(0.945 * g.shape[0]) :] = 0
    return 255 - s


def cands(k):
    im = cv2.imread(f"img/{k}.png")
    H, W = im.shape[:2]
    c = cv2.imread(f"cl/{k}.png", 0)
    g = im[..., 0]
    d = cv2.subtract(cv2.cvtColor(im, 6), 0)
    im = np.dstack([d, strokes(d, c), c])
    return im, json.load(open(f"parse/{k}.json"))


def crop(im, c, al, j=None):
    H, W = im.shape[:2]
    x0, y0, x1, y1 = c["b"]
    bw, bh = x1 - x0, y1 - y0
    w = max(bw * 1.25, 420) + 60
    h = max(bh * 1.7, 150) + 30
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    if bw < 360:
        cx = x0 + w * 0.42 - 30
    if j:
        w *= j[0]
        h *= j[1]
        cx += j[2]
        cy += j[3]
    M = np.float32([[CW / w, 0, CW / 2 - cx * CW / w], [0, CH / h, CH / 2 - cy * CH / h]])
    ox, oy = max(0, int(cx - w / 2) - 8), max(0, int(cy - h / 2) - 8)
    sub = im[oy : int(cy + h / 2) + 8, ox : int(cx + w / 2) + 8]
    Ms = M.copy()
    Ms[0, 2] += M[0, 0] * ox
    Ms[1, 2] += M[1, 1] * oy
    # shrink with area averaging first so thin strokes survive
    f = max(1, int(round(min(w / CW, h / CH))))
    g = cv2.warpAffine(cv2.blur(sub, (f, f)) if f > 1 else sub, Ms, (CW, CH), borderValue=(255, 255, 255))

    def box(b):
        m = np.zeros((CH, CW), "uint8")
        p = M @ np.array([[b[0], b[2]], [b[1], b[3]], [1, 1]])
        cv2.rectangle(m, (int(p[0, 0]), int(p[1, 0])), (int(p[0, 1]), int(p[1, 1])), 255, -1)
        return m

    o = np.zeros((CH, CW), "uint8")
    n = o.copy()
    for q in al:
        if q is not c and abs(q["b"][1] - y0) < h:
            o |= box(q["b"])
    return np.stack([255 - g[..., 1], box(c["b"]), o // 2 + (255 - g[..., 2]) // 2])


def label(k, im, cs):
    H, W = im.shape[:2]
    y = np.zeros(len(cs))
    for s in G[k]["selected_items"]:
        b = [s["bbox"][0] * W, s["bbox"][1] * H, s["bbox"][4] * W, s["bbox"][5] * H]
        best = (0, None)
        for i, c in enumerate(cs):
            a = c["b"]
            iw = min(a[2], b[2]) - max(a[0], b[0])
            ih = min(a[3], b[3]) - max(a[1], b[1])
            if iw > 0 and ih > 0:
                u = iw * ih / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - iw * ih)
                best = max(best, (u, i), key=lambda t: t[0])
        if best[0] > 0.35:
            y[best[1]] = 1
    return y


def net(pre=True):
    return timm.create_model(os.environ.get("NET", "resnet18.a1_in1k"), pretrained=pre, num_classes=1)


def T(b):
    return (torch.from_numpy(np.stack(b)).float() / 255 - 0.2) / 0.3


def train(pages, ep=7, seed=0, syn=0.45, lr=5e-4):
    import marks

    torch.manual_seed(seed)
    R = random.Random(seed)
    pg = []
    for k in pages:
        im, cs = cands(k)
        if cs:
            pg.append((im, cs, label(k, im, cs)))
    m = net()
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0.05)
    bs = 32
    t0 = time.time()
    N = sum(len(c) for _, c, _ in pg)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=N // bs * ep + ep, pct_start=0.15)
    for e in range(ep):
        data = []
        for im, cs, y in pg:
            q, z = marks.markup(im, cs, y, R, syn) if syn and e < ep - 1 else (im, y)
            data += [(q, c, cs, t) for c, t in zip(cs, z)]
        m.train()
        R.shuffle(data)
        L = n = 0
        for i in range(0, len(data) - bs + 1, bs):
            B = data[i : i + bs]
            x = [
                crop(
                    im,
                    c,
                    al,
                    (R.uniform(0.85, 1.2), R.uniform(0.85, 1.2), R.uniform(-20, 20), R.uniform(-8, 8)),
                )
                for im, c, al, _ in B
            ]
            y = torch.tensor([b[3] for b in B]).float()
            with torch.autocast("cpu", torch.bfloat16):
                z = m(T(x))[:, 0]
            l = torch.nn.functional.binary_cross_entropy_with_logits(z.float(), y * 0.95 + 0.02)
            opt.zero_grad()
            l.backward()
            opt.step()
            sch.step()
            L += l.item()
            n += 1
        print("ep", e, round(L / n, 4), round(time.time() - t0), flush=True)
    return m


def infer(m, k):
    im, cs = cands(k)
    m.eval()
    if not cs:
        return cs, []
    with torch.no_grad(), torch.autocast("cpu", torch.bfloat16):
        return cs, torch.sigmoid(m(T([crop(im, c, cs) for c in cs]))[:, 0].float()).tolist()


def folds(n=3):
    # keep repeated pages together
    import re

    W = {
        k: set(re.findall(r"[a-z]{4,}", " ".join(a["content"] for a in G[k]["annotations"]).lower()))
        for k in S["dev"]
        if ex(k)
    }
    F = []
    for k in W:
        for f in F:
            if len(W[k] & W[f[0]]) >= 0.5 * len(W[k] | W[f[0]]):
                f.append(k)
                break
        else:
            F.append([k])
    random.Random(1).shuffle(F)
    out = [[] for _ in range(n)]
    for f in F:
        min(out, key=len).extend(f)
    return out


def ivalid(m, k):
    """Average over small shifts and scales."""
    im, cs = cands(k)
    m.eval()
    if not cs:
        return []
    out = 0
    for j in (None, (1.1, 1.05, 8, 3), (0.92, 0.95, -8, -3)):
        with torch.no_grad(), torch.autocast("cpu", torch.bfloat16):
            out = out + torch.sigmoid(m(T([crop(im, c, cs, j) for c in cs]))[:, 0].float()) / 3
    return out.tolist()


if __name__ == "__main__":
    # cnn.py fold|all epochs seed
    f, ep, sd = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    D = [k for k in S["dev"] if ex(k)]
    if f == "all":
        tr, va = D, []
    else:
        F = folds()
        tr = [k for i, q in enumerate(F) if i != int(f) for k in q]
        va = F[int(f)]
    m = train(tr, ep=ep, seed=sd, syn=0.55)
    torch.save(m.state_dict(), f"cnn_{f}_{sd}.pt")
    if va:
        P = {k: ivalid(m, k) for k in va}
        json.dump(P, open(f"cv_{f}_{sd}.json", "w"))
        Y = []
        Q = []
        for k in va:
            im, cs = cands(k)
            Y += list(label(k, im, cs))
            Q += P[k]
        from sklearn.metrics import average_precision_score as ap

        print("AP", ap(np.array(Y), np.array(Q)))
