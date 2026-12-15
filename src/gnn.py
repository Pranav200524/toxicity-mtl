"""Directed message-passing network (D-MPNN, Chemprop-style) written in plain PyTorch, multi-task with masked loss."""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from rdkit import Chem
from mtl import masked_task_losses, val_auc, N_PRIMARY

ELEM = ["C", "N", "O", "S", "F", "Cl", "Br", "I", "P"]
HYB = [Chem.HybridizationType.SP, Chem.HybridizationType.SP2, Chem.HybridizationType.SP3]
BT = [Chem.BondType.SINGLE, Chem.BondType.DOUBLE, Chem.BondType.TRIPLE, Chem.BondType.AROMATIC]


def oh(v, choices):
    o = [0.0] * (len(choices) + 1); o[choices.index(v) if v in choices else -1] = 1.0; return o


def mol_graph(smi):
    m = Chem.MolFromSmiles(smi)
    xa = np.array([oh(a.GetSymbol(), ELEM) + oh(a.GetDegree(), [0, 1, 2, 3, 4, 5]) + oh(a.GetFormalCharge(), [-1, 0, 1]) +
                   oh(a.GetTotalNumHs(), [0, 1, 2, 3, 4]) + oh(a.GetHybridization(), HYB) + [float(a.GetIsAromatic()), float(a.IsInRing())]
                   for a in m.GetAtoms()], dtype=np.float32)
    src, dst, xb = [], [], []
    for b in m.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        f = oh(b.GetBondType(), BT) + [float(b.GetIsConjugated()), float(b.IsInRing())]
        src += [i, j]; dst += [j, i]; xb += [f, f]          # edge 2k and 2k+1 are reverses
    if not src: src, dst, xb = [0], [0], [[0.0] * 7]       # single-atom molecule
    return xa, np.array(src), np.array(dst), np.array(xb, dtype=np.float32)


def collate(graphs):
    xa, S, Dd, XB, rev, batch, ao, eo = [], [], [], [], [], [], 0, 0
    for k, (a, s, d, b) in enumerate(graphs):
        n_e = len(s); xa.append(a); S.append(s + ao); Dd.append(d + ao); XB.append(b)
        r = (np.arange(n_e) ^ 1) if n_e > 1 else np.zeros(n_e, int)
        rev.append(r + eo); batch.append(np.full(len(a), k)); ao += len(a); eo += n_e
    t = lambda x, dt=None: torch.tensor(np.concatenate(x), dtype=dt)
    return t(xa), t(S, torch.long), t(Dd, torch.long), t(XB), t(rev, torch.long), t(batch, torch.long), len(graphs)


class DMPNN(nn.Module):
    def __init__(self, n_out, fa=33, fb=7, h=256, steps=3, p=0.2, d_feat=0):
        super().__init__()
        self.Wi = nn.Linear(fa + fb, h, bias=False); self.Wh = nn.Linear(h, h, bias=False)
        self.Wo = nn.Linear(fa + h, h); self.steps = steps; self.p = p
        self.ffn = nn.Sequential(nn.Linear(h + d_feat, 512), nn.ReLU(), nn.Dropout(0.3), nn.Linear(512, n_out))

    def forward(self, g, feats=None):
        xa, S, Dd, XB, rev, batch, B = g
        h0 = F.relu(self.Wi(torch.cat([xa[S], XB], 1))); h = h0
        for _ in range(self.steps):
            agg = torch.zeros(len(xa), h.shape[1]).index_add_(0, Dd, h)       # sum of incoming messages per atom
            m = agg[S] - h[rev]                                               # exclude the reverse edge
            h = F.dropout(F.relu(h0 + self.Wh(m)), self.p, self.training)
        agg = torch.zeros(len(xa), h.shape[1]).index_add_(0, Dd, h)
        ha = F.relu(self.Wo(torch.cat([xa, agg], 1)))
        cnt = torch.zeros(B).index_add_(0, batch, torch.ones(len(xa))).clamp(min=1)
        z = torch.zeros(B, ha.shape[1]).index_add_(0, batch, ha) / cnt[:, None]
        if feats is not None: z = torch.cat([z, feats], 1)
        return self.ffn(z)


def train_gnn(D, graphs, seed, feats=None, epochs=40, patience=8, lr=1e-3, bs=64, aux=True):
    torch.manual_seed(seed); rs = np.random.RandomState(seed)
    T = len(D["tasks"]["all"]) if aux else N_PRIMARY
    Y = torch.tensor(D["Y"][:, :T]); M = torch.tensor(D["mask"][:, :T])
    tr, va, te = (np.array(D["split"][k]) for k in ["train", "val", "test"])
    pos = (Y[tr] * M[tr]).sum(0); neg = ((1 - Y[tr]) * M[tr]).sum(0); pw = (neg / pos.clamp(min=1)).clamp(1, 50)
    Ft = None if feats is None else torch.tensor(feats)
    net = DMPNN(T, d_feat=0 if feats is None else feats.shape[1]); opt = torch.optim.AdamW(net.parameters(), lr, weight_decay=1e-5)
    run = lambda idx: net(collate([graphs[i] for i in idx]), None if Ft is None else Ft[idx])
    best, state, bad = -1, None, 0
    for ep in range(epochs):
        net.train(); perm = rs.permutation(tr)
        for i in range(0, len(perm), bs):
            b = perm[i:i + bs]
            tl = masked_task_losses(run(b), Y[b], M[b], pw, torch.ones(len(b)))
            loss = tl.sum() / T; opt.zero_grad(); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad(): pv = torch.cat([torch.sigmoid(run(va[i:i + 256])) for i in range(0, len(va), 256)]).numpy()
        s = val_auc(D, pv)
        if s > best: best, bad, state = s, 0, {k: v.clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= patience: break
    net.load_state_dict(state); net.eval()
    with torch.no_grad():
        pv = torch.cat([torch.sigmoid(run(va[i:i + 256])) for i in range(0, len(va), 256)]).numpy()
        pt = torch.cat([torch.sigmoid(run(te[i:i + 256])) for i in range(0, len(te), 256)]).numpy()
    return dict(net=net, val=pv, test=pt, best_val=best, epochs=ep + 1)
