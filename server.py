"""ToxScreen API + web UI.   Run:  .venv/bin/python server.py   ->  http://127.0.0.1:8000"""
import sys, os, json, threading, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
os.chdir(os.path.dirname(os.path.abspath(__file__)))
from xgboost import XGBClassifier  # noqa: must precede torch (OpenMP)
import torch; torch.set_num_threads(1)
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from rdkit import Chem, RDLogger; RDLogger.DisableLog("rdApp.*")
from rdkit.Chem import AllChem, Draw, Descriptors
from rdkit.Chem.Draw import rdMolDraw2D
from rdkit.Chem.FilterCatalog import FilterCatalog, FilterCatalogParams
from sklearn.metrics import roc_auc_score
from ensemble import Ensemble
from suggest import suggest

import joblib
from rdkit.Chem import QED, rdMolDescriptors, Lipinski, RDConfig
try:
    sys.path.append(os.path.join(RDConfig.RDContribDir, "SA_Score")); import sascorer
except Exception: sascorer = None
app = FastAPI(title="ToxScreen")
LOCK = threading.Lock()
E = Ensemble(); K = len(E.names); D = E.D
_fp = AllChem.GetMorganGenerator(radius=2, fpSize=2048)
_cat = FilterCatalogParams(); _cat.AddCatalog(FilterCatalogParams.FilterCatalogs.BRENK); _cat.AddCatalog(FilterCatalogParams.FilterCatalogs.PAINS)
CAT = FilterCatalog(_cat)
TRAIN = np.array(D["split"]["train"]); SM = D["smiles"]

IDX = {s_: i for i, s_ in enumerate(SM)}
# What each Tox21 assay measures. All are cell-based laboratory screens: "active" means the compound triggered the signal, not that it poisons people.
INFO = {
 "NR-AR": ("Androgen receptor (cell-based, full length)", "Receptor for male sex hormones such as testosterone. Activation by a chemical can disturb hormone-controlled development and fertility."),
 "NR-AR-LBD": ("Androgen receptor, ligand-binding domain", "Same receptor tested on only its hormone-binding part. A second, more specific readout of androgen-like activity."),
 "NR-AhR": ("Aryl hydrocarbon receptor", "Cell sensor for aromatic pollutants such as dioxins and polycyclic aromatic hydrocarbons. It switches on detoxifying enzymes; strong activation is linked to these pollutants' toxicity."),
 "NR-Aromatase": ("Aromatase (CYP19A1) inhibition", "Aromatase is the enzyme that turns androgens into estrogens. Chemicals that inhibit it can upset the estrogen/androgen balance."),
 "NR-ER": ("Estrogen receptor alpha (cell-based)", "Receptor for estrogen. Activation means the chemical mimics estrogen, a typical endocrine-disruptor effect (for example bisphenol A)."),
 "NR-ER-LBD": ("Estrogen receptor alpha, ligand-binding domain", "Same receptor tested on its hormone-binding part only; confirms estrogen-like activity."),
 "NR-PPAR-gamma": ("PPAR-gamma", "Receptor that controls fat-cell development and sugar and fat metabolism. Activation by a chemical can disturb metabolism."),
 "SR-ARE": ("Antioxidant response element (Nrf2)", "Stress pathway that switches on when cells face oxidative stress, for example from reactive chemicals."),
 "SR-ATAD5": ("ATAD5 level (DNA damage)", "ATAD5 protein builds up when DNA replication is stressed, so activity points to possible genotoxicity (damage to DNA)."),
 "SR-HSE": ("Heat shock response element", "Stress pathway that reacts to misfolded proteins, heat, and toxic metals or chemicals."),
 "SR-MMP": ("Mitochondrial membrane potential", "Measures damage to the cell's energy-producing mitochondria. A drop in membrane potential signals mitochondrial toxicity."),
 "SR-p53": ("p53 pathway", "p53 is the cell's DNA-damage guardian. Activation signals that the chemical has damaged DNA or stressed the cell cycle.")}
EXAMPLES = [
    {"name": "Aspirin", "smiles": "CC(=O)Oc1ccccc1C(=O)O"}, {"name": "Benzidine", "smiles": "Nc1ccc(cc1)c1ccc(N)cc1"},
    {"name": "4-Chloro-2-nitroaniline", "smiles": "O=[N+]([O-])c1ccc(Cl)cc1N"}, {"name": "Bisphenol A", "smiles": "CC(C)(c1ccc(O)cc1)c1ccc(O)cc1"},
    {"name": "Caffeine", "smiles": "Cn1cnc2c1c(=O)n(C)c(=O)n2C"}, {"name": "Benzo[a]pyrene", "smiles": "c1ccc2c(c1)cc1ccc3cccc4ccc2c1c34"},
    {"name": "Tributyltin chloride", "smiles": "CCCC[Sn](Cl)(CCCC)CCCC"}, {"name": "Paracetamol", "smiles": "CC(=O)Nc1ccc(O)cc1"}]
PATHWAY = {"NR-AR": "Nuclear receptor", "NR-AR-LBD": "Nuclear receptor", "NR-AhR": "Nuclear receptor", "NR-Aromatase": "Nuclear receptor",
           "NR-ER": "Nuclear receptor", "NR-ER-LBD": "Nuclear receptor", "NR-PPAR-gamma": "Nuclear receptor",
           "SR-ARE": "Stress response", "SR-ATAD5": "Stress response", "SR-HSE": "Stress response", "SR-MMP": "Stress response", "SR-p53": "Stress response"}


CLIN = {n: joblib.load(f"models/clinical/{n.lower()}.joblib") for n in ("Ames", "ClinTox") if os.path.exists(f"models/clinical/{n.lower()}.joblib")}
CLIN_INFO = json.load(open("results/clinical.json")) if os.path.exists("results/clinical.json") else {}
CLIN_TITLE = {"Ames": "Mutagenicity (Ames test)", "ClinTox": "Clinical-trial toxicity (ClinTox)"}


def clin_predict(x, score):
    out = {}
    for n, c in CLIN.items():
        X = np.hstack([x, np.log(np.clip(score, 1e-6, 1 - 1e-6) / (1 - np.clip(score, 1e-6, 1 - 1e-6)))[None]]) if c["features"] == "+Tox21 scores" else x
        z = np.mean([np.log(np.clip(m.predict_proba(X)[0, 1], 1e-6, 1 - 1e-6) / (1 - np.clip(m.predict_proba(X)[0, 1], 1e-6, 1 - 1e-6))) for m in c["models"]]); p = float(1 / (1 + np.exp(-z)))
        tt = CLIN_INFO.get(n, {}).get("tiers", {}); tier_ = "high" if p >= c.get("high_cut", 2) else "low" if p <= c.get("low_cut", -1) else "medium"
        rate = next((r["toxic_rate"] for r in tt.get("table", []) if r["tier"] == tier_), None)
        out[n] = dict(title=CLIN_TITLE[n], prob=p, tier=tier_, measured_rate=rate, base_rate=tt.get("base_rate"),
                      label="TOXIC" if tier_ == "high" else "non-toxic" if tier_ == "low" else "UNCERTAIN")
    return out


def druglike(mol):
    mw, lp, hbd, hba = Descriptors.MolWt(mol), Descriptors.MolLogP(mol), Lipinski.NumHDonors(mol), Lipinski.NumHAcceptors(mol)
    viol = int(mw > 500) + int(lp > 5) + int(hbd > 5) + int(hba > 10)
    return dict(qed=float(QED.qed(mol)), lipinski_violations=viol, tpsa=float(rdMolDescriptors.CalcTPSA(mol)), rotb=int(rdMolDescriptors.CalcNumRotatableBonds(mol)),
                hbd=int(hbd), hba=int(hba), sa=float(sascorer.calculateScore(mol)) if sascorer else None)


def verdict(eps, n_unc, clin, domain):
    """Transparent summary rule. A Tox21 call only counts as strong when its ensemble-confidence tier is 'high'.
    ClinTox 'high' tier alone is only a note: measured toxic rate in that tier is about 24%, so most such molecules are not toxic."""
    calls = [e for e in eps if e["label"] == "TOXIC"]; strong = [e for e in calls if e.get("tier") == "high"]
    ames_hi = clin.get("Ames", {}).get("tier") == "high"; ct_hi = clin.get("ClinTox", {}).get("tier") == "high"
    note = " ClinTox risk tier is high (about 24% of such molecules were toxic in held-out data)." if ct_hi else ""
    if len(strong) >= 3 or (ames_hi and strong):
        lvl, why = "STOP", "Several confident toxicity signals agree."
    elif calls or ames_hi:
        lvl, why = "CAUTION", "At least one toxicity signal (%d assay call%s, Ames tier %s); confirm with a lab assay before progressing." % (len(calls), "" if len(calls) == 1 else "s", clin.get("Ames", {}).get("tier", "n/a"))
    elif domain == "outside" or n_unc >= 6:
        lvl, why = "CAUTION", "No toxic call, but the evidence is uncertain or the structure is unfamiliar."
    else:
        lvl, why = "GO", "No toxic call on any Tox21 assay and Ames risk is not high; the structure is familiar."
    return dict(level=lvl, reason=why + note)


def svg(mol, w=320, h=240, hl=None):
    d = rdMolDraw2D.MolDraw2DSVG(w, h); d.drawOptions().clearBackground = False
    if hl: rdMolDraw2D.PrepareAndDrawMolecule(d, mol, highlightAtoms=[int(a) for a in hl], highlightAtomColors={int(a): (0.95, 0.45, 0.4) for a in hl})
    else: rdMolDraw2D.PrepareAndDrawMolecule(d, mol)
    d.FinishDrawing(); return d.GetDrawingText()


def neighbors(fp_arr, k=5):
    inter = E.Xtr @ fp_arr; sim = inter / (E.Xtr.sum(1) + fp_arr.sum() - inter + 1e-9); out = []
    for j in np.argsort(-sim)[:k]:
        i = int(TRAIN[j]); lab = {E.names[t]: int(D["Y"][i, t]) for t in range(K) if D["mask"][i, t] > 0}
        out.append(dict(smiles=SM[i], similarity=float(sim[j]), svg=svg(Chem.MolFromSmiles(SM[i]), 200, 150),
                        active=[n for n, v in lab.items() if v == 1], tested=len(lab)))
    return out


def alerts(mol):
    seen, out = set(), []
    for m in CAT.GetMatches(mol):
        d = m.GetDescription()
        if d in seen: continue
        seen.add(d); atoms = sorted({p[1] for fm in m.GetFilterMatches(mol) for p in fm.atomPairs})
        out.append(dict(name=d, source=m.GetProp("FilterSet") if "FilterSet" in m.GetPropList() else "Brenk/PAINS", svg=svg(mol, 260, 190, atoms)))
    return out[:6]


class Q(BaseModel): smiles: str
class B(BaseModel): smiles: list[str]


def run(smi):
    with LOCK: return E.predict(smi)


@app.get("/")
def index(): return FileResponse("frontend/dist/index.html")


@app.get("/api/clinical")
def clinical_info(): return dict(models=CLIN_INFO, rules=json.load(open("results/rule_validation2.json")) if os.path.exists("results/rule_validation2.json") else {})


@app.get("/api/assays")
def assays(): return [dict(name=k, full=v[0], means=v[1], pathway=PATHWAY[k]) for k, v in INFO.items()]


@app.get("/api/examples")
def examples(): return EXAMPLES


@app.post("/api/predict")
def predict(q: Q):
    smi = q.smiles.strip()
    if not smi: raise HTTPException(400, "Empty input")
    R = run(smi)
    if R is None: raise HTTPException(422, "Could not parse this SMILES string. Check the syntax.")
    mol, sc = R["mol"], np.ravel(R["score"]); spread = np.ravel(R["model_spread"]); per = {k: np.ravel(v) for k, v in R["per_model"].items()}
    can = Chem.MolToSmiles(mol); ki = IDX.get(can); known = None
    if ki is not None: known = dict(split=next(k for k in ("train", "val", "test") if ki in set(D["split"][k])), n_labelled=int((D["mask"][ki, :K] > 0).sum()))
    eps = [dict(name=E.names[t], full=INFO[E.names[t]][0], means=INFO[E.names[t]][1],
                measured=(int(D["Y"][ki, t]) if ki is not None and D["mask"][ki, t] > 0 else None), pathway=PATHWAY.get(E.names[t], ""), score=float(sc[t]), label=R["label"][t], spread=float(spread[t]), tier=tier(E.names[t], float(sc[t])),
                models={k: float(v[t]) for k, v in per.items()}) for t in range(K)]
    with LOCK: sg = suggest(E, smi, k=5)
    clin = clin_predict(R["x"], sc)
    for x in (sg["suggestions"] if sg else []):
        x["clin"] = clin_predict(x.pop("_x"), x.pop("_score"))
    sug = [dict(smiles=x["smiles"], confirmed=x["confirmed"], evidence_ames=x["evidence_ames"],
                clin={k: dict(prob=c["prob"], delta=c["prob"] - clin[k]["prob"], label=c["label"]) for k, c in x["clin"].items()}, svg=svg(Chem.MolFromSmiles(x["smiles"]), 240, 180), rule=x["rule"], similarity=x["similarity"], risk=x["risk"],
                delta=x["delta"], uncertain=sum(l == "UNCERTAIN" for l in x["label"]), evidence=x["evidence"]) for x in (sg["suggestions"] if sg else [])]
    sim = float(R["similarity"])
    return dict(canonical=Chem.MolToSmiles(mol), known=known, svg=svg(mol, 360, 280), mean_risk=float(sc.mean()), max_risk=float(sc.max()),
                n_toxic=sum(e["label"] == "TOXIC" for e in eps), n_uncertain=sum(e["label"] == "UNCERTAIN" for e in eps), similarity=sim,
                domain="inside" if sim >= 0.5 else "outside", endpoints=eps, neighbors=neighbors(R["fp"]), alerts=alerts(mol), suggestions=sug,
                clinical=clin, druglike=druglike(mol), verdict=verdict(eps, sum(e["label"] == "UNCERTAIN" for e in eps), clin, "inside" if sim >= 0.5 else "outside"), mw=float(Descriptors.MolWt(mol)), logp=float(Descriptors.MolLogP(mol)), heavy=int(mol.GetNumHeavyAtoms()))


@app.post("/api/batch")
def batch(b: B):
    rows = []
    for s in [x.strip() for x in b.smiles if x.strip()][:500]:
        try: R = run(s)
        except Exception: R = None
        if R is None: rows.append(dict(smiles=s, valid=False)); continue
        sc = np.ravel(R["score"]); top = int(np.argmax(sc))
        rows.append(dict(smiles=s, valid=True, mean_risk=float(sc.mean()), max_risk=float(sc.max()), top_endpoint=E.names[top], n_toxic=sum(l == "TOXIC" for l in R["label"]),
                         n_uncertain=sum(l == "UNCERTAIN" for l in R["label"]), similarity=float(R["similarity"]), in_domain=bool(R["similarity"] >= 0.5)))
    return dict(rows=sorted(rows, key=lambda r: -r.get("mean_risk", -1)))


ST_FILE, CUT_FILE, TRUST_FILE = "results/selftest_full.json", "results/confidence_cutoffs.json", "results/trust_eval2.json"
CUT = json.load(open(CUT_FILE)) if os.path.exists(CUT_FILE) else {}
lgt = lambda p: float(np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6))))


def tier(name, score):
    c = CUT.get(name)
    if not c: return None
    z = abs(lgt(score)); return "high" if z >= c["q70"] else "medium" if z >= c["q50"] else "low"


def sel_auc(S, Y, M, rows, frac):
    """Mean over endpoints of ROC-AUC, keeping the `frac` most confident (largest |z|) predictions per endpoint."""
    a = []
    for t in range(K):
        m = rows[M[rows, t]]; 
        if len(m) < 10: continue
        keep = m[np.argsort(-np.abs(S[m, t]))[: max(int(len(m) * frac), 5)]]; y = Y[keep, t]
        if len(set(y)) > 1: a.append(roc_auc_score(y, S[keep, t]))
    return float(np.mean(a)) if a else np.nan


@app.get("/api/trust")
def trust(): return json.load(open(TRUST_FILE)) if os.path.exists(TRUST_FILE) else {}


@app.get("/api/selftest")
def selftest(refresh: bool = False):
    """Evaluate the deployed ensemble on ALL held-out scaffold-split TEST molecules; bootstrap 95% CIs. Cached on disk."""
    global CUT
    if os.path.exists(ST_FILE) and not refresh: return json.load(open(ST_FILE))
    te = np.array(D["split"]["test"]); t0 = time.time(); S, L, keep = [], [], []
    for i in te:
        R = run(SM[i])
        if R is None: continue
        sc = np.clip(np.ravel(R["score"]), 1e-6, 1 - 1e-6); S.append(np.log(sc / (1 - sc))); L.append(R["label"]); keep.append(i)
    S, keep = np.array(S), np.array(keep); Y, M = D["Y"][keep, :K], D["mask"][keep, :K] > 0; N = len(keep)
    CUT = {E.names[t]: dict(q50=float(np.quantile(np.abs(S[:, t]), 0.5)), q70=float(np.quantile(np.abs(S[:, t]), 0.7))) for t in range(K)}
    json.dump(CUT, open(CUT_FILE, "w"))
    per = []
    for t in range(K):
        m = M[:, t]; y = Y[m, t]
        per.append(dict(name=E.names[t], auc=float(roc_auc_score(y, S[m, t])) if len(set(y)) > 1 else None, n=int(m.sum()), positives=int(y.sum())))
    FR = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]; allr = np.arange(N); rng = np.random.RandomState(0)
    curve = [dict(coverage=f, auc=sel_auc(S, Y, M, allr, f)) for f in FR]
    boots = {f: [] for f in FR}
    for _ in range(150):
        r = rng.choice(N, N)
        for f in (0.3, 1.0): boots[f].append(sel_auc(S, Y, M, r, f))
    ci = lambda v: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]
    tot = single = dec_ok = 0
    for r, lab in enumerate(L):
        for t in range(K):
            if not M[r, t]: continue
            tot += 1
            if lab[t] != "UNCERTAIN": single += 1; dec_ok += (lab[t] == "TOXIC") == bool(Y[r, t])
    out = dict(n_molecules=int(N), seconds=round(time.time() - t0, 1), mean_auc=curve[-1]["auc"], mean_auc_ci=ci(boots[1.0]), top30_auc=curve[1]["auc"], top30_auc_ci=ci(boots[0.3]),
               per_endpoint=per, trust_curve=curve, conformal=dict(target=0.8, decided_share=single / tot, label_accuracy_when_decided=dec_ok / max(dec_n := single, 1)))
    json.dump(out, open(ST_FILE, "w")); return out


@app.get("/api/benchmark")
def benchmark():
    return dict(models=[dict(n="XGBoost", v=0.778), dict(n="D-MPNN (graph net)", v=0.781), dict(n="D-MPNN + descriptors", v=0.784), dict(n="Single-task NN", v=0.784),
                        dict(n="Distilled student MLP", v=0.788), dict(n="Multi-task NN", v=0.789), dict(n="Random forest", v=0.791), dict(n="ToxCast cascade", v=0.792),
                        dict(n="Ensemble (6 models)", v=0.8095, best=True)],
                note="Mean ROC-AUC over 12 Tox21 endpoints, 3 scaffold splits x 3 seeds (9 runs). Ensemble beats the best single model in 9/9 runs (Wilcoxon p=0.004).",
                proposal=dict(rf_morgan=0.689, ensemble_split0=0.786), external=dict(clintox_zero_shot=0.667, clintox_rf=0.836),
                rules=json.load(open("results/rule_validation.json")) if os.path.exists("results/rule_validation.json") else {})


if os.path.isdir("frontend/dist/assets"): app.mount("/assets", StaticFiles(directory="frontend/dist/assets"), name="assets")


if __name__ == "__main__":
    import uvicorn; uvicorn.run(app, host="127.0.0.1", port=8000, log_level="warning")
