import argparse, json, time, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from data import make_dataset
from model import ResNet1D, Classifier
import pretext

torch.set_num_threads(2)

def pretrain(x_unlab, epochs, active, seed, log=True):
    torch.manual_seed(seed)
    enc = ResNet1D(); net = Classifier(enc, pretext.N_CLASSES)
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-4)
    X = torch.from_numpy(x_unlab); n = len(X)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=epochs * (n // 256))
    for ep in range(epochs):
        net.train(); perm = torch.randperm(n); tot = acc = 0
        for i in range(n // 256):
            xb, yb = pretext.sample(X[perm[i * 256:(i + 1) * 256]], active)
            out = net(xb); loss = F.cross_entropy(out, yb)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            tot += loss.item(); acc += (out.argmax(1) == yb).float().mean().item()
        if log: print(f"  pretext ep {ep+1:2d}/{epochs} loss {tot/(n//256):.3f} acc {acc/(n//256):.3f}", flush=True)
    return enc

@torch.no_grad()
def features(enc, x):
    enc.eval(); return torch.cat([enc(torch.from_numpy(x[i:i+1000])) for i in range(0, len(x), 1000)]).numpy()

def linear_probe(enc, xtr, ytr, xte, yte):
    ftr, fte = features(enc, xtr), features(enc, xte)
    sc = StandardScaler().fit(ftr)
    clf = LogisticRegression(max_iter=2000, C=1.0).fit(sc.transform(ftr), ytr)
    return clf.score(sc.transform(fte), yte)

def finetune(enc_init, xtr, ytr, xte, yte, seed, epochs=80, lr=1e-3):
    torch.manual_seed(seed)
    enc = ResNet1D()
    if enc_init is not None: enc.load_state_dict(enc_init.state_dict())
    net = Classifier(enc, 3); opt = torch.optim.AdamW(net.parameters(), lr, weight_decay=1e-3)
    X, Y = torch.from_numpy(xtr), torch.from_numpy(ytr).long(); bs = min(64, len(X))
    for ep in range(epochs):
        net.train(); perm = torch.randperm(len(X))
        for i in range(0, len(X), bs):
            idx = perm[i:i+bs]
            if len(idx) < 2: continue
            loss = F.cross_entropy(net(X[idx]), Y[idx]); opt.zero_grad(); loss.backward(); opt.step()
    net.eval()
    with torch.no_grad():
        pred = torch.cat([net(torch.from_numpy(xte[i:i+1000])).argmax(1) for i in range(0, len(xte), 1000)]).numpy()
    return (pred == yte).mean()

def handcrafted(x):
    r = x; a = np.abs(r)
    ac = lambda v, k: (v[:, :-k] * v[:, k:]).mean(1) / (v.var(1) + 1e-8)
    a_c = a - a.mean(1, keepdims=True)
    lev = (r[:, :-1] * a[:, 1:]).mean(1)
    return np.stack([ac(r, 1), ac(a_c, 1), ac(a_c, 5), ac(r**2 - (r**2).mean(1, keepdims=True), 1),
                     lev, (r**3).mean(1), (r**4).mean(1)], 1)

def hand_probe(xtr, ytr, xte, yte):
    ftr, fte = handcrafted(xtr), handcrafted(xte); sc = StandardScaler().fit(ftr)
    return LogisticRegression(max_iter=2000).fit(sc.transform(ftr), ytr).score(sc.transform(fte), yte)

def subsample(x, y, n, rng):
    idx = np.concatenate([rng.choice(np.where(y == k)[0], n, replace=False) for k in range(3)])
    return x[idx], y[idx]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--unlab", type=int, default=12000)   # unlabelled windows per regime (pool is mixed, labels discarded)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--budgets", type=int, nargs="+", default=[5, 20, 100])
    ap.add_argument("--active", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--out", default="results.json")
    a = ap.parse_args()
    t0 = time.time()
    xu, _ = make_dataset(a.unlab // 3, seed=1)            # labels thrown away
    xl, yl = make_dataset(1000, seed=2)                    # labelled pool
    xte, yte = make_dataset(1000, seed=3)                  # held-out test
    res = {}
    for seed in range(a.seeds):
        print(f"[seed {seed}] pretraining on {len(xu)} unlabelled windows, tasks={a.active}", flush=True)
        enc = pretrain(xu, a.epochs, tuple(a.active), seed, log=(seed == 0))
        rand_enc = ResNet1D()
        torch.manual_seed(100 + seed); rand_enc = ResNet1D()
        for n in a.budgets:
            rng = np.random.default_rng(1000 * seed + n); xs, ys = subsample(xl, yl, n, rng)
            r = {"handcrafted+LR": hand_probe(xs, ys, xte, yte),
                 "random-init frozen+LR": linear_probe(rand_enc, xs, ys, xte, yte),
                 "TimeNet frozen+LR": linear_probe(enc, xs, ys, xte, yte),
                 "scratch supervised": finetune(None, xs, ys, xte, yte, seed),
                 "TimeNet fine-tuned": finetune(enc, xs, ys, xte, yte, seed)}
            for k, v in r.items(): res.setdefault(str(n), {}).setdefault(k, []).append(float(v))
            print(f"  n/class={n:4d} " + " | ".join(f"{k}: {v:.3f}" for k, v in r.items()), flush=True)
    json.dump(res, open(a.out, "w"), indent=1)
    print(f"done in {time.time()-t0:.0f}s")
