import json, re, random, collections

G = json.load(open("gt.json"))
ids = sorted(G)
p = {k: k for k in ids}


def f(x):
    while p[x] != x:
        x = p[x]
    return x


W = {
    k: set(re.findall(r"[a-z]{4,}", " ".join(a["content"] for a in G[k]["annotations"]).lower())) for k in ids
}
for i, a in enumerate(ids):
    for b in ids[:i]:
        if len(W[a] & W[b]) >= 0.5 * len(W[a] | W[b]):
            p[f(a)] = f(b)
C = collections.defaultdict(list)
for k in ids:
    C[f(k)].append(k)
typ = lambda k: "exam" if 116 <= int(k[-3:]) <= 187 or 257 <= int(k[-3:]) else "form"
R = random.Random(2026)
dev = []
for t in ("exam", "form"):
    g = [c for c in C.values() if typ(c[0]) == t]
    R.shuffle(g)
    n = sum(map(len, g))
    got = 0
    for c in g:
        if got + len(c) <= n / 2:
            dev += c
            got += len(c)
S = {"dev": sorted(dev), "test": sorted(set(ids) - set(dev))}
json.dump(S, open("split.json", "w"))
for s in S:
    print(
        s,
        len(S[s]),
        {
            t: (sum(typ(k) == t for k in S[s]), sum(len(G[k]["selected_items"]) for k in S[s] if typ(k) == t))
            for t in ("exam", "form")
        },
    )
print([k[-3:] for k in S["dev"]])
