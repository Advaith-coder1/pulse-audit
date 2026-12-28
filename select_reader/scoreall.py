import json, score, full, ens, os

G, S, T = full.G, full.S, score.TOK
t, f = 0.45, 0.75
q = json.load(open("test_exam.json"))
te = {k: full.exam(k, ens.nms(p, c, f), t) for k, (p, c) in q.items()}
te.update(json.load(open("test_form.json")))
d = {}
for i in range(3):
    a, b = json.load(open(f"cv{i}.json")), json.load(open(f"cv_{i}_1.json"))
    for k in a:
        d[k] = full.exam(k, ens.nms([(x + y) / 2 for x, y in zip(a[k], b[k])], ens.comps(k), f), t)
d.update(json.load(open("form_dev.json")))
assert set(te) == set(S["test"]) and set(d) == set(S["dev"]), (len(te), len(d))
json.dump({**te, **d}, open("pred_all.json", "w"))
ex = full.ex


def row(n, P, ids):
    print(
        f"{n:22}",
        " | ".join("%s P %.3f R %.3f F1 %.3f" % (m, *score.f1(G, P, ids, tk)) for m, tk in T.items()),
    )


A = {**te, **d}
row("TEST 243", te, S["test"])
row(" test exam", te, [k for k in S["test"] if ex(k)])
row(" test forms", te, [k for k in S["test"] if not ex(k)])
row("dev 242 (out of fold)", d, S["dev"])
row("ALL 485", A, S["test"] + S["dev"])
import random

R = random.Random(0)
b = []
for _ in range(1000):
    s = R.choices(S["test"], k=len(S["test"]))
    b.append(score.f1(G, te, s, score.tok_a)[2])
b.sort()
print("test F1 95% range, words+marks", round(b[25], 3), round(b[975], 3))
