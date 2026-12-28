import json, cv2, pickle, bd, bf, random
from multiprocessing import Pool

S = json.load(open("split.json"))
D = [k for k in S["dev"] if 116 <= int(k[-3:]) <= 187 or 257 <= int(k[-3:])]
random.Random(0).shuffle(D)


def one(k):
    g = cv2.imread(f"img/{k}.png", 0)
    b, _ = bd.detect(g)
    o = []
    for q in b:
        f = bf.feat(g, q)
        if f and f[0] > 0.3 and f[1] < 0.7 and f[7] < 1.25:
            x, y, w, h = q[:4]
            p = max(3, int(0.3 * max(w, h)))
            if y > p and x > p:
                o.append(
                    cv2.resize(
                        g[y - p : y + h + p, x - p : x + w + p], (40, 40), interpolation=cv2.INTER_AREA
                    )
                )
    return o


if __name__ == "__main__":
    A = sum(Pool(3).map(one, D[:50]), [])
    print(len(A))
    pickle.dump(A, open("bneg.pkl", "wb"))
