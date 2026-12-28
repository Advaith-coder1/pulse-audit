import json, cv2, numpy as np, sys, os

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "python"))
import detector as d


def feats(ink, b):
    x, y, w, h = b
    r = ink[y : y + h, x : x + w]
    n = max(2, round(0.14 * w))
    s = [r[:n].any(0).mean(), r[-n:].any(0).mean(), r[:, :n].any(1).mean(), r[:, -n:].any(1).mean()]
    return min(s)


if __name__ == "__main__":
    D = json.load(open("split.json"))["dev"]
    C = []
    for k in D:
        try:
            B = json.load(open(f"box/{k}.json"))
        except:
            continue
        g = cv2.imread(f"img/{k}.png", 0)
        ink = d.binarize(g, 31, 10, 0) > 0
        for x, y, w, h, f, c in B:
            if w < 19 or h < 19 or abs(w / h - 1) > 0.2 or feats(ink, (x, y, w, h)) < 0.93:
                continue
            a = g[max(0, y - 6) : y + h + 6, max(0, x - 6) : x + w + 6]
            C.append((k, x, y, w, h, f, c, cv2.resize(a, (44, 44))))
    print(len(C), sum(q[6] for q in C))
    import pickle

    pickle.dump(C, open("cand.pkl", "wb"))
    import random

    random.Random(0).shuffle(C)
    for nm, L in (("ck", [q for q in C if q[6]]), ("em", [q for q in C if not q[6]])):
        L = L[:660]
        im = [q[7] for q in L]
        im += [im[0] * 0] * (-len(im) % 44)
        cv2.imwrite(f"{nm}.png", np.vstack([np.hstack(im[i : i + 44]) for i in range(0, len(im), 44)]))
        print(nm, len(L))
