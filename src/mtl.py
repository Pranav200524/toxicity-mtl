"""Core library: data loading, multi-task MLP, masked class-weighted loss,
generalization-aware adaptive task weighting, and the four optional extensions:
  scaf_rw  - scaffold-aware sample reweighting
  feats    - 'morgan' or 'rich' (Morgan + MACCS + RDKit descriptors)
  hier     - mechanism-hierarchy outputs (NR / SR pathway heads) + consistency loss
  init     - self-supervised (denoising autoencoder) pretrained trunk
"""
import json, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from collections import Counter
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, balanced_accuracy_score

P = "data/processed"
N_PRIMARY = 12
NR, SR = list(range(0, 7)), list(range(7, 12))
torch.set_num_threads(8)


def load():
    D = {k: np.load(f"{P}/{k}.npy") for k in ["X", "Y", "mask", "maccs", "desc"]}
    D["split"] = json.load(open(f"{P}/split.json"))
    D["tasks"] = json.load(open(f"{P}/tasks.json"))
    D["smiles"] = json.load(open(f"{P}/smiles.json"))
    D["scaf"] = json.load(open(f"{P}/scaffolds.json"))
    return D


def build_features(D, kind):
    X = D["X"].astype(np.float32)
    if kind == "morgan":
        return X
    tr = D["split"]["train"]
    d = np.sign(D["desc"]) * np.log1p(np.abs(D["desc"]))
    mu, sd = d[tr].mean(0), d[tr].std(0) + 1e-6
    d = np.clip((d - mu) / sd, -5, 5).astype(np.float32)
    return np.concatenate([X, D["maccs"].astype(np.float32), d], 1)


# ---------------------------------------------------------------- metrics
def best_threshold(y, p):
    ts = np.linspace(0.05, 0.95, 91)
    return ts[int(np.argmax([balanced_accuracy_score(y, p >= t) for t in ts]))]


def evaluate(D, P_val, P_test, n_tasks=N_PRIMARY):
    """P_val/P_test: probabilities (n_idx, >=n_tasks). Returns per-task metric dict lists."""
    out = {k: [] for k in ["roc", "pr", "f1", "bacc"]}
    vi, ti = D["split"]["val"], D["split"]["test"]
    for t in range(n_tasks):
        mv, mt = D["mask"][vi, t] > 0, D["mask"][ti, t] > 0
        yv, yt = D["Y"][vi, t][mv], D["Y"][ti, t][mt]
        pt = P_test[:, t][mt]
        if len(set(yt)) < 2:
            for k in out: out[k].append(np.nan)
            continue
        th = best_threshold(yv, P_val[:, t][mv]) if len(set(yv)) > 1 else 0.5
        out["roc"].append(roc_auc_score(yt, pt)); out["pr"].append(average_precision_score(yt, pt))
        out["f1"].append(f1_score(yt, pt >= th)); out["bacc"].append(balanced_accuracy_score(yt, pt >= th))
    return out


def val_auc(D, p, n_tasks=N_PRIMARY):
    vi = D["split"]["val"]; s = []
    for t in range(n_tasks):
        m = D["mask"][vi, t] > 0; y = D["Y"][vi, t][m]
        if len(set(y)) > 1: s.append(roc_auc_score(y, p[:, t][m]))
    return float(np.mean(s))


# ---------------------------------------------------------------- model
class Net(nn.Module):
    def __init__(self, d_in, n_out, h=(1024, 512), p=0.3):
        super().__init__()
        layers, d = [], d_in
        for k in h:
            layers += [nn.Linear(d, k), nn.ReLU(), nn.Dropout(p)]; d = k
        self.trunk = nn.Sequential(*layers)
        self.head = nn.Linear(d, n_out)   # one output unit per endpoint = separate heads

    def forward(self, x):
        return self.head(self.trunk(x))


def pretrain_trunk(Xfp, epochs=15, seed=0, drop=0.2, h=(1024, 512), bs=256):
    """Denoising autoencoder on binary fingerprints: drop 20% of bits, reconstruct all."""
    torch.manual_seed(seed)
    enc = Net(Xfp.shape[1], 1, h)
    dec = nn.Linear(h[-1], Xfp.shape[1])
    opt = torch.optim.Adam(list(enc.trunk.parameters()) + list(dec.parameters()), 1e-3)
    X = torch.tensor(Xfp)
    for ep in range(epochs):
        perm = torch.randperm(len(X)); tot = 0
        for i in range(0, len(X), bs):
            xb = X[perm[i:i + bs]]
            xn = xb * (torch.rand_like(xb) > drop)
            loss = F.binary_cross_entropy_with_logits(dec(enc.trunk(xn)), xb)
            opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item() * len(xb)
        print(f"  pretrain ep{ep} loss {tot / len(X):.4f}")
    return enc.trunk.state_dict()


# ---------------------------------------------------------------- training
def masked_task_losses(logits, y, m, pos_w, sw):
    """per-task masked weighted BCE, shape (T,)"""
    l = F.binary_cross_entropy_with_logits(logits, y, reduction="none")
    l = l * (1 + (pos_w - 1) * y) * sw[:, None]   # class weighting + sample weights
    return (l * m).sum(0) / m.sum(0).clamp(min=1)


def train(D, X, seed, aux=True, adaptive=False, scaf_rw=False, hier=False, init=None,
          aux_w0=1.0, epochs=60, patience=12, lr=1e-3, wd=1e-5, bs=128, eta=5.0, wmin=0.0, warmup=0, verbose=False):
    torch.manual_seed(seed); np.random.seed(seed)
    T = len(D["tasks"]["all"]) if aux else N_PRIMARY
    Y = torch.tensor(D["Y"][:, :T]); M = torch.tensor(D["mask"][:, :T])
    Xt = torch.tensor(X)
    tr, va, te = (np.array(D["split"][k]) for k in ["train", "val", "test"])

    # pathway-level labels (hierarchy)
    n_out = T
    if hier:
        yp = torch.stack([(Y[:, g] * M[:, g]).max(1).values for g in (NR, SR)], 1)
        mp = torch.stack([M[:, g].max(1).values for g in (NR, SR)], 1)
        Yf, Mf = torch.cat([Y, yp], 1), torch.cat([M, mp], 1); n_out = T + 2
    else:
        Yf, Mf = Y, M

    pos = (Yf[tr] * Mf[tr]).sum(0); neg = ((1 - Yf[tr]) * Mf[tr]).sum(0)
    pos_w = (neg / pos.clamp(min=1)).clamp(1, 50)

    sw_all = torch.ones(len(Xt))
    if scaf_rw:
        cnt = Counter(D["scaf"][i] for i in tr)
        w = np.array([1 / np.sqrt(cnt[D["scaf"][i]]) for i in tr]); w = w / w.mean()
        sw_all[tr] = torch.tensor(w, dtype=torch.float32)

    net = Net(Xt.shape[1], n_out)
    if init is not None: net.trunk.load_state_dict(init)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
    tw = torch.ones(T); tw[N_PRIMARY:] = aux_w0       # task weights
    ema_cos = torch.zeros(T)
    best, best_state, bad, hist = -1, None, 0, []
    trunk_params = list(net.trunk.parameters())

    def total_loss(xb, yb, mb, swb, tw, train_mode=True):
        lg = net(xb)
        tl = masked_task_losses(lg, yb, mb, pos_w, swb)
        loss = (tl[:T] * tw).sum() / tw.sum()
        if hier:
            loss = loss + 0.5 * tl[T:].mean()
            pm = torch.sigmoid(lg[:, :N_PRIMARY])
            for k, g in enumerate((NR, SR)):
                viol = F.relu(pm[:, g] - torch.sigmoid(lg[:, T + k:T + k + 1])) * mb[:, g]
                loss = loss + 0.5 * viol.sum() / mb[:, g].sum().clamp(min=1)
        return loss, tl

    for ep in range(epochs):
        net.train(); perm = np.random.permutation(tr)
        for i in range(0, len(perm), bs):
            b = perm[i:i + bs]
            loss, _ = total_loss(Xt[b], Yf[b], Mf[b], sw_all[b], tw)
            opt.zero_grad(); loss.backward(); opt.step()

        if adaptive and aux and ep >= warmup:
            # validation-guided task weighting: align each auxiliary task's gradient on the
            # shared trunk with the gradient of the primary (Tox21) loss on scaffold-separated val data
            net.eval()
            def grad_of(idx, task_mask_fn):
                lg = net(Xt[idx])
                tl = masked_task_losses(lg, Yf[idx], Mf[idx], pos_w, sw_all[idx])
                g = torch.autograd.grad(task_mask_fn(tl), trunk_params, retain_graph=False, allow_unused=True)
                return torch.cat([x.flatten() for x in g if x is not None])
            gval = grad_of(torch.tensor(va), lambda tl: tl[:N_PRIMARY].mean())
            sub = torch.tensor(np.random.choice(tr, 1024, replace=False))
            lg = net(Xt[sub]); tl = masked_task_losses(lg, Yf[sub], Mf[sub], pos_w, sw_all[sub])
            for j in range(N_PRIMARY, T):
                g = torch.autograd.grad(tl[j], trunk_params, retain_graph=True, allow_unused=True)
                g = torch.cat([x.flatten() for x in g if x is not None])
                c = F.cosine_similarity(g, gval, dim=0)
                ema_cos[j] = 0.7 * ema_cos[j] + 0.3 * c
                tw[j] = (tw[j] * torch.exp(eta * ema_cos[j])).clamp(wmin, 2.0)
        hist.append(tw[N_PRIMARY:].tolist())

        net.eval()
        with torch.no_grad(): pv = torch.sigmoid(net(Xt[va]))[:, :T].numpy()
        s = val_auc(D, pv)
        if verbose: print(f"ep{ep} val_auc {s:.4f}")
        if s > best:
            best, bad = s, 0
            best_state = {k: v.clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= patience: break
    net.load_state_dict(best_state); net.eval()
    with torch.no_grad():
        pv = torch.sigmoid(net(Xt[va]))[:, :T].numpy(); pt = torch.sigmoid(net(Xt[te]))[:, :T].numpy()
    return dict(net=net, val=pv, test=pt, best_val=best, weights=hist, epochs=ep + 1)


def predict_mc(net, x, n=30):
    """MC-dropout: mean and std of sigmoid outputs."""
    net.train()
    with torch.no_grad():
        ps = torch.stack([torch.sigmoid(net(torch.tensor(x))) for _ in range(n)])
    net.eval()
    return ps.mean(0).numpy(), ps.std(0).numpy()


def featurize_rich(D, mol):
    """Rich feature vector (Morgan + MACCS + scaled descriptors) for one RDKit mol, using TRAIN statistics."""
    from rdkit.Chem import AllChem, MACCSkeys, Descriptors
    fp = AllChem.GetMorganGenerator(radius=2, fpSize=2048).GetFingerprintAsNumPy(mol).astype(np.float32)
    mac = np.array(list(MACCSkeys.GenMACCSKeys(mol)), dtype=np.float32)
    d = np.array([f(mol) for _, f in Descriptors._descList], dtype=np.float64)
    d = np.clip(np.nan_to_num(d, nan=0.0, posinf=0.0, neginf=0.0), -1e6, 1e6)
    tr = D["split"]["train"]; ref = np.sign(D["desc"][tr]) * np.log1p(np.abs(D["desc"][tr]))
    d = np.sign(d) * np.log1p(np.abs(d))
    d = np.clip((d - ref.mean(0)) / (ref.std(0) + 1e-6), -5, 5).astype(np.float32)
    return fp, np.concatenate([fp, mac, d])
