"""Remove pen strokes from printed text, trained on strokes drawn over clean print."""

import cv2, numpy as np, random, torch, sys, time, cnn, marks
from torch import nn


class UNet(nn.Module):
    def __init__(s, c=20):
        super().__init__()
        b = lambda i, o: nn.Sequential(
            nn.Conv2d(i, o, 3, padding=1),
            nn.BatchNorm2d(o),
            nn.ReLU(),
            nn.Conv2d(o, o, 3, padding=1),
            nn.BatchNorm2d(o),
            nn.ReLU(),
        )
        s.a = b(1, c)
        s.b = b(c, 2 * c)
        s.c = b(2 * c, 4 * c)
        s.d = b(4 * c, 6 * c)
        s.u3 = b(10 * c, 4 * c)
        s.u2 = b(6 * c, 2 * c)
        s.u1 = b(3 * c, c)
        s.o = nn.Conv2d(c, 1, 1)
        s.p = nn.MaxPool2d(2)
        s.up = nn.Upsample(scale_factor=2)

    def forward(s, x):
        a = s.a(x)
        b = s.b(s.p(a))
        c = s.c(s.p(b))
        d = s.d(s.p(c))
        u = s.u3(torch.cat([s.up(d), c], 1))
        u = s.u2(torch.cat([s.up(u), b], 1))
        u = s.u1(torch.cat([s.up(u), a], 1))
        return s.o(u)  # share of the ink that is print


PH, PW = 96, 320


def train(steps=900, bs=8):
    torch.manual_seed(0)
    R = random.Random(5)
    pg = []
    for k in cnn.S["dev"]:
        if not cnn.ex(k):
            continue
        im, cs = cnn.cands(k)
        if cs:
            y = cnn.label(k, im, cs)
            # leave out options that already carry a mark, or sit next to one
            ok = [
                i
                for i, c in enumerate(cs)
                if not any(
                    y[j]
                    and abs((cs[j]["b"][1] + cs[j]["b"][3] - c["b"][1] - c["b"][3]) / 2) < 140
                    and abs(cs[j]["b"][0] - c["b"][0]) < 200
                    for j in range(len(cs))
                )
            ]
            if ok:
                pg.append((im, cs, ok))
    m = UNet()
    o = torch.optim.AdamW(m.parameters(), 2e-3)
    sc = torch.optim.lr_scheduler.OneCycleLR(o, 3e-3, total_steps=steps + 1)
    t0 = time.time()
    L = 0
    for n in range(steps):
        X = []
        Y = []
        while len(X) < bs:
            im, cs, ok = R.choice(pg)
            c = cs[R.choice(ok)]
            x0, y0, x1, y1 = c["b"]
            H, W = im.shape[:2]
            cx = R.uniform(x0, max(x0 + 1, x1 - PW * 0.4)) if x1 - x0 > PW else x0 - 30
            sx = int(np.clip(cx - 10, 0, W - PW))
            sy = int(np.clip((y0 + y1) / 2 - PH / 2 + R.uniform(-15, 15), 0, H - PH))
            Y0 = max(0, sy - 120)
            X0 = max(0, sx - 150)
            sub = im[Y0 : sy + PH + 120, X0 : sx + PW + 150].copy()
            ref = sub.copy()
            for q in R.choices(
                [c] + [d for d in cs if abs(d["b"][1] - y0) < 90 and abs(d["b"][0] - x0) < 60],
                k=R.choice([1, 1, 2]),
            ):
                marks.draw(sub, {"b": [q["b"][0] - X0, q["b"][1] - Y0, q["b"][2] - X0, q["b"][3] - Y0]}, R)
            f = lambda a: cv2.cvtColor(a[sy - Y0 : sy - Y0 + PH, sx - X0 : sx - X0 + PW], 6)
            a, b = f(sub), f(ref)
            if a.shape != (PH, PW) or (a != b).sum() < 30:
                continue
            X.append(a)
            Y.append(b)
        x = 1 - torch.from_numpy(np.stack(X)).float()[:, None] / 255
        y = 1 - torch.from_numpy(np.stack(Y)).float()[:, None] / 255
        with torch.autocast("cpu", torch.bfloat16):
            z = m(x)
        z = torch.sigmoid(z.float())
        w = 1 + 8 * ((x - y).abs() > 0.05) + 3 * (x > 0.2)
        l = (w * (z - y).abs()).mean()
        o.zero_grad()
        l.backward()
        o.step()
        sc.step()
        L += l.item()
        if n % 100 == 99:
            print(n, round(L / 100, 4), round(time.time() - t0), flush=True)
            L = 0
    torch.save(m.state_dict(), "clean.pt")
    return m


M = None


def clean(g):
    """g: grey crop; returns the crop with pen strokes taken out."""
    global M
    if M is None:
        M = UNet()
        M.load_state_dict(torch.load("clean.pt"))
        M.eval()
    h, w = g.shape
    p = cv2.copyMakeBorder(g, 0, -h % 8, 0, -w % 8, cv2.BORDER_REPLICATE)
    with torch.no_grad(), torch.autocast("cpu", torch.bfloat16):
        z = torch.sigmoid(M(1 - torch.from_numpy(p).float()[None, None] / 255).float())[0, 0].numpy()
    return (255 * (1 - z)).clip(0, 255).astype("uint8")[:h, :w]


if __name__ == "__main__":
    train(int(sys.argv[1]))
