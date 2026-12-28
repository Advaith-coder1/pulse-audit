"""Predict the test pages with everything frozen. Writes pred_test.json; does not touch labels."""

import json, sys, os, torch, cnn, forms, full, ens
from multiprocessing import Pool

S = json.load(open("split.json"))
D = S["test"]
part = sys.argv[1]
if part == "forms":
    F = [k for k in D if not cnn.ex(k)]
    P = dict(zip(F, Pool(4).map(forms.predict, F, chunksize=2)))
    json.dump(P, open("test_form.json", "w"))
    print(len(P), sum(map(len, P.values())))
else:
    X = [k for k in D if cnn.ex(k)]
    Q = {k: 0 for k in X}
    ms = sys.argv[2:]
    for n in ms:
        m = cnn.net(False)
        m.load_state_dict(torch.load(n))
        m.eval()
        for k in X:
            v = cnn.ivalid(m, k)
            Q[k] = [a + b / len(ms) for a, b in zip(Q[k] or [0] * len(v), v)]
        print(n, flush=True)
    json.dump({k: [Q[k], ens.comps(k)] for k in X}, open("test_exam.json", "w"))
