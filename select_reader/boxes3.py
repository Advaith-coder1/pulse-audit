import cv2, numpy as np, bd, bf, bnet, torch, json, sys

M = None


def model():
    global M
    if M is None:
        M = bnet.net()
        M.load_state_dict(torch.load("bnet.pt"))
        M.eval()
        torch.set_num_threads(1)
    return M


def find(g):
    C = [(c, 1) for c in bd.detect(g, raw=True)] + [
        (c, 0.93) for c in bd.detect(g, raw=True, gap=9, lo=17) if c[0] > 0.95
    ]
    seen = set()
    L = []
    cnt = {}
    PAD = 32
    G = cv2.copyMakeBorder(g, PAD, PAD, PAD, PAD, cv2.BORDER_REPLICATE)
    X = []
    for (sup, x, y, X1, Y1), wt in C:
        k = ((x + X1) // 5, (y + Y1) // 5, (X1 - x) // 4, (Y1 - y) // 4)
        if k in seen:
            continue
        seen.add(k)
        q = (x + X1) // 24, (y + Y1) // 24
        if cnt.get(q, 0) > 7 or len(L) > 30000:
            continue
        cnt[q] = cnt.get(q, 0) + 1
        x, y, w, h = int(x), int(y), int(X1 - x + 1), int(Y1 - y + 1)
        L.append(((x, y, w, h), sup * wt))
        p = max(3, int(0.3 * max(w, h)))
        X.append(
            cv2.resize(
                G[y + PAD - p : y + h + PAD + p, x + PAD - p : x + w + PAD + p],
                (40, 40),
                interpolation=cv2.INTER_AREA,
            )
        )
    if not L:
        return []
    P = bnet.prob(model(), X)
    out = []
    for i in sorted(np.flatnonzero(P[:, 0] < 0.5), key=lambda i: -(1 - P[i, 0]) * (0.5 + 0.5 * L[i][1])):
        x, y, w, h = L[i][0]
        if any(
            min(x + w, o[0] + o[2]) - max(x, o[0]) > 0.2 * min(w, o[2])
            and min(y + h, o[1] + o[3]) - max(y, o[1]) > 0.2 * min(h, o[3])
            for o in out
        ):
            continue
        c = int(P[i, 1:].argmax()) + 1
        out.append((x, y, w, h, float(1 - P[i, 0]), c))
    return out


if __name__ == "__main__":
    from multiprocessing import Pool

    S = json.load(open("split.json"))
    D = [
        k
        for k in S["dev"] + (S["test"] if "all" in sys.argv else [])
        if not (116 <= int(k[-3:]) <= 187 or 257 <= int(k[-3:]))
    ]
    import os

    os.makedirs("box3", exist_ok=True)

    def one(k):
        b = find(cv2.imread(f"img/{k}.png", 0))
        json.dump(b, open(f"box3/{k}.json", "w"))
        return k, b

    if len(sys.argv) > 1 and "all" not in sys.argv:
        D = [k for k in D if k[-3:] in sys.argv[1:]]
    A = Pool(3).map(one, D, chunksize=2)
    print(sum(len(b) for _, b in A), np.bincount([q[5] for _, b in A for q in b]))
