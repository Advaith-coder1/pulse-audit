import pickle, numpy as np, cv2
from sklearn.svm import SVC

X, Y, Z, grp = pickle.load(open("ticks.pkl", "rb"))
V = X[:, :256]


def ncc(t):
    t = t - t.mean()
    v = V - V.mean(1, keepdims=True)
    return v @ t / (np.linalg.norm(v, axis=1) * np.linalg.norm(t) + 1e-9)


t = V[np.flatnonzero(Y == 1)[0]]
for _ in range(5):
    c = ncc(t)
    t = V[c > 0.75].mean(0)
u = V[Y == 2].mean(0)
for _ in range(3):
    cx = ncc(u)
    u = V[cx > 0.85].mean(0)
print(np.histogram(c, np.arange(0.3, 1.01, 0.05)))
print(np.histogram(cx, np.arange(0.3, 1.01, 0.05)))


def sh(ix):
    L = [Z[i] for i in ix][:192]
    L += [np.zeros((40, 40), "uint8")] * (-len(L) % 48)
    return [np.hstack(L[i : i + 48]) for i in range(0, len(L), 48)] + [np.full((8, 1920), 128, "uint8")]


R = []
for a, b in ((0.8, 1), (0.65, 0.8), (0.55, 0.65)):
    R += sh(np.flatnonzero((c >= a) & (c < b)))
for a, b in ((0.85, 1), (0.75, 0.85)):
    R += sh(np.flatnonzero((cx >= a) & (cx < b)))
cv2.imwrite("t.png", np.vstack(R))
np.save("tt.npy", np.stack([t, u]))
