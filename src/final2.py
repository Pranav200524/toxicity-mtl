"""SG-CE: Similarity-Gated Conformal Ensemble, plus distillation, GNN baselines, conformal sets, timing.
Runs on 3 scaffold splits x 3 seeds; base predictions cached in results/cache/."""
import sys, os, json, copy, time, pickle, numpy as np, pandas as pd, torch
sys.path.insert(0, "src")
from collections import defaultdict
from mtl import *
from gnn import *
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, MACCSkeys, Descriptors
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
RDLogger.DisableLog("rdApp.*")
os.makedirs("results/cache", exist_ok=True)
D0 = load(); K = N_PRIMARY; TAU = 0.02; ALPHA = 0.2; NZ = 12000
lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
sg = lambda z: 1 / (1 + np.exp(-z))
G = pickle.load(open("data/processed/graphs.pkl", "rb"))

# ---------- unlabeled ZINC molecules for distillation (raw features cached once)
if not os.path.exists("data/processed/zinc_desc.npy"):
    z = pd.read_csv("data/zinc250k.csv")["smiles"].str.strip().sample(NZ, random_state=1)
    gen = AllChem.GetMorganGenerator(radius=2, fpSize=2048); fx, fm, fd = [], [], []
    for s in z:
        m = Chem.MolFromSmiles(s)
        if m is None: continue
        fx.append(gen.GetFingerprintAsNumPy(m).astype(np.float32)); fm.append(np.array(list(MACCSkeys.GenMACCSKeys(m)), dtype=np.float32))
        fd.append(np.clip(np.nan_to_num([f(m) for _, f in Descriptors._descList], nan=0, posinf=0, neginf=0), -1e6, 1e6))
    np.save("data/processed/zinc_x.npy", np.stack(fx)); np.save("data/processed/zinc_maccs.npy", np.stack(fm)); np.save("data/processed/zinc_desc.npy", np.stack(fd).astype(np.float32))
ZX, ZM, ZD = (np.load(f"data/processed/zinc_{k}.npy") for k in ["x", "maccs", "desc"])


def make_split(seed):
    if seed == 0: return D0["split"]
    rng = np.random.RandomState(seed); n = len(D0["smiles"]); g = defaultdict(list)
    for i, s in enumerate(D0["scaf"]): g[s].append(i)
    groups = list(g.values()); big = [x for x in groups if len(x) > 0.005 * n]; small = [x for x in groups if len(x) <= 0.005 * n]
    rng.shuffle(big); rng.shuffle(small); tr, va, te = [], [], []
    for x in big + small:
        if len(tr) + len(x) <= 0.8 * n: tr += x
        elif len(va) + len(x) <= 0.1 * n: va += x
        else: te += x
    return {"train": tr, "val": va, "test": te}


def zinc_rich(D):
    tr = D["split"]["train"]; ref = np.sign(D["desc"][tr]) * np.log1p(np.abs(D["desc"][tr])); mu, sd = ref.mean(0), ref.std(0) + 1e-6
    d = np.clip((np.sign(ZD) * np.log1p(np.abs(ZD)) - mu) / sd, -5, 5).astype(np.float32)
    return np.concatenate([ZX, ZM, d], 1)


def tanimoto_max(Xa, Xb, chunk=500):
    out = []
    for i in range(0, len(Xa), chunk):
        a = Xa[i:i + chunk]; inter = a @ Xb.T; out.append((inter / (a.sum(1)[:, None] + Xb.sum(1)[None] - inter + 1e-9)).max(1))
    return np.concatenate(out)


def auc_of(D, idxset, p, t, sel=None):
    ii = np.array(D["split"][idxset]); m = D["mask"][ii, t] > 0
    if sel is not None: m = m & sel
    y = D["Y"][ii, t][m]; return roc_auc_score(y, p[m, t]) if len(set(y)) > 1 else np.nan


def base_models(D, split_seed, seed):
    f = f"results/cache/s{split_seed}_{seed}.pkl"
    if os.path.exists(f): return pickle.load(open(f, "rb"))
    tr, va, te = (np.array(D["split"][k]) for k in ["train", "val", "test"])
    Xr = build_features(D, "rich"); Zr = zinc_rich(D); P = {}; lat = {}
    nz = len(Zr)
    for name in ["XGB", "RF"]:
        pv, pt, pz = np.zeros((len(va), K)), np.zeros((len(te), K)), np.zeros((nz, K)); t0 = time.time()
        for t in range(K):
            m = D["mask"][tr, t] > 0; y = D["Y"][tr, t][m]
            c = (XGBClassifier(n_estimators=300, max_depth=5, learning_rate=0.05, subsample=0.8, colsample_bytree=0.3, n_jobs=1, random_state=seed, verbosity=0,
                               scale_pos_weight=(y == 0).sum() / max((y == 1).sum(), 1)) if name == "XGB" else
                 RandomForestClassifier(300, class_weight="balanced_subsample", n_jobs=-1, random_state=seed))
            c.fit(Xr[tr][m], y); pv[:, t] = c.predict_proba(Xr[va])[:, 1]; pt[:, t] = c.predict_proba(Xr[te])[:, 1]; pz[:, t] = c.predict_proba(Zr)[:, 1]
        P[name] = (pv, pt, pz)
    for name, kw in [("NN_single", dict(aux=False)), ("MTL", {})]:
        r = train(D, Xr, seed, **kw); net = r["net"]
        with torch.no_grad(): pz = torch.sigmoid(net(torch.tensor(Zr)))[:, :K].numpy()
        P[name] = (r["val"][:, :K], r["test"][:, :K], pz)
    r = train_gnn(D, G, seed); P["GNN"] = (r["val"][:, :K], r["test"][:, :K], None)
    Fr = build_features(D, "rich")[:, 2048:]  # MACCS + descriptors as extra graph-level input
    r = train_gnn(D, G, seed, feats=Fr); P["GNN+feat"] = (r["val"][:, :K], r["test"][:, :K], None)
    pickle.dump(P, open(f, "wb")); return P


def std_logits(P, names):
    zv, zt, st = {}, {}, {}
    for n in names:
        v = lg(P[n][0]); mu, sd = v.mean(0), v.std(0) + 1e-6; st[n] = (mu, sd)
        zv[n], zt[n] = (v - mu) / sd, (lg(P[n][1]) - mu) / sd
    return zv, zt, st


def conformal(D, pv, pt, sim_te):
    """class-conditional (Mondrian) split conformal per task, calibrated on val. Returns summary dict."""
    vi, ti = np.array(D["split"]["val"]), np.array(D["split"]["test"]); R = defaultdict(list)
    for t in range(K):
        mv, mt = D["mask"][vi, t] > 0, D["mask"][ti, t] > 0; yv, yt = D["Y"][vi, t][mv], D["Y"][ti, t][mt]
        if len(set(yv)) < 2 or len(set(yt)) < 2: continue
        q = {}
        for c in (0, 1):
            s = 1 - (pv[mv, t] if c == 1 else 1 - pv[mv, t]); s = np.sort(s[yv == c]); n = len(s)
            q[c] = s[min(int(np.ceil((n + 1) * (1 - ALPHA))) - 1, n - 1)]
        p = pt[mt, t]; in1 = (1 - p) <= q[1]; in0 = p <= q[0]   # in set if 1-p_c <= q_c
        cov = np.where(yt == 1, in1, in0); single = in1 ^ in0; pred = in1.astype(int)
        R["coverage"].append(cov.mean()); R["single"].append(single.mean()); R["both"].append((in1 & in0).mean()); R["empty"].append((~in1 & ~in0).mean())
        if single.sum() > 20 and len(set(yt[single])) > 1:
            R["bacc_single"].append(balanced_accuracy_score(yt[single], pred[single])); R["roc_single"].append(roc_auc_score(yt[single], p[single]))
        if (~single).sum() > 20 and len(set(yt[~single])) > 1: R["roc_uncertain"].append(roc_auc_score(yt[~single], p[~single]))
    return {k: float(np.mean(v)) for k, v in R.items()}


out = {}; timing = {}
for split_seed in [0, 1, 2]:
    D = copy.copy(D0); D["split"] = make_split(split_seed)
    tr, va, te = (np.array(D["split"][k]) for k in ["train", "val", "test"])
    Xtr = D["X"][tr].astype(np.float32)
    sim_v = tanimoto_max(D["X"][va].astype(np.float32), Xtr); sim_t = tanimoto_max(D["X"][te].astype(np.float32), Xtr)
    edges = np.quantile(sim_v, [1 / 3, 2 / 3]); bv, bt = np.digitize(sim_v, edges), np.digitize(sim_t, edges)
    for seed in [0, 1, 2]:
        P = base_models(D, split_seed, seed); names = ["XGB", "RF", "NN_single", "MTL", "GNN", "GNN+feat"]
        res = {n: evaluate(D, P[n][0], P[n][1]) for n in names}
        zv, zt, st = std_logits(P, names)
        auc_t = np.array([[auc_of(D, "val", P[n][0], t) for n in names] for t in range(K)])             # tasks x models
        auc_b = np.array([[np.nanmean([auc_of(D, "val", P[n][0], t, bv == b) for t in range(K)]) for n in names] for b in range(3)])
        def blend(wfun, split="both"):
            pv, pt = np.zeros((len(va), K)), np.zeros((len(te), K))
            for t in range(K):
                for sidx, (Z, bins, dst) in enumerate([(zv, bv, pv), (zt, bt, pt)]):
                    w = wfun(t, bins); dst[:, t] = sg(sum(w[:, i] * Z[n][:, t] for i, n in enumerate(names)))
            return pv, pt
        sm = lambda a: (lambda e: e / e.sum(-1, keepdims=True))(np.exp((a - np.nanmax(a, -1, keepdims=True)) / TAU))
        wU = lambda t, bins: np.full((len(bins), len(names)), 1 / len(names))
        wG = lambda t, bins: np.tile(sm(np.nan_to_num(auc_t[t], nan=0.5)), (len(bins), 1))
        wS = lambda t, bins: sm(np.nan_to_num(0.5 * auc_t[t][None] + 0.5 * auc_b[bins], nan=0.5))
        ens = {"Uniform_ensemble": blend(wU), "GAE": blend(wG), "SG-CE (similarity-gated)": blend(wS)}
        for n, (pv, pt) in ens.items(): res[n] = evaluate(D, pv, pt)
        # distillation of the 4 feature-based teachers into one MLP using unlabeled ZINC molecules
        teach = ["XGB", "RF", "NN_single", "MTL"]; Zr = zinc_rich(D)
        tz = np.mean([(lg(P[n][2]) - st[n][0]) / st[n][1] for n in teach], 0).astype(np.float32); ttar = torch.tensor(sg(tz))
        torch.manual_seed(seed); student = Net(Zr.shape[1], K); opt = torch.optim.AdamW(student.parameters(), 1e-3, weight_decay=1e-5); Zt_ = torch.tensor(Zr)
        for ep in range(25):
            student.train(); perm = torch.randperm(len(Zt_))
            for i in range(0, len(perm), 256):
                b = perm[i:i + 256]; loss = F.binary_cross_entropy_with_logits(student(Zt_[b]), ttar[b]); opt.zero_grad(); loss.backward(); opt.step()
        student.eval(); Xr = torch.tensor(build_features(D, "rich"))
        with torch.no_grad(): sv, stt = torch.sigmoid(student(Xr[va])).numpy(), torch.sigmoid(student(Xr[te])).numpy()
        res["Distilled student (1 MLP)"] = evaluate(D, sv, stt)
        cf = {n: conformal(D, *ens[n], sim_t) for n in ["GAE", "SG-CE (similarity-gated)"]}
        # accuracy by similarity bin for the best methods
        binauc = {n: [float(np.nanmean([auc_of(D, "test", pt, t, bt == b) for t in range(K)])) for b in range(3)] for n, (pv, pt) in
                  [("RF", (None, P["RF"][1])), ("GAE", ens["GAE"]), ("SG-CE (similarity-gated)", ens["SG-CE (similarity-gated)"]), ("GNN", (None, P["GNN"][1]))]}
        if split_seed == 0 and seed == 0:   # inference efficiency (model-only latency on test set)
            Xr_np = build_features(D, "rich"); t0 = time.time()
            with torch.no_grad(): student(Xr[te]); timing["student_ms_per_1k"] = (time.time() - t0) / len(te) * 1e6
            timing["student_params"] = sum(p.numel() for p in student.parameters()); timing["gnn_params"] = sum(p.numel() for p in train_gnn(D, G, 0, epochs=1)["net"].parameters())
        for n, m in res.items():
            out.setdefault(f"split{split_seed}", {}).setdefault(n, []).append({k: float(np.nanmean(v)) for k, v in m.items()})
        out.setdefault(f"split{split_seed}", {}).setdefault("_conformal", []).append(cf); out[f"split{split_seed}"].setdefault("_binauc", []).append(binauc)
        print(f"split{split_seed} seed{seed}: " + " | ".join(f"{n} {np.nanmean(res[n]['roc']):.3f}" for n in res), flush=True)
        json.dump({"out": out, "timing": timing}, open("results/final2_metrics.json", "w"))
print("DONE")
