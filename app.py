"""Streamlit interface: ensemble prediction + conformal 'toxic / non-toxic / UNCERTAIN' + applicability domain + substructure highlights.
Run:  .venv/bin/streamlit run app.py   (build the models first with: .venv/bin/python src/ensemble.py)
"""
import sys
import xgboost   # keep first: must load before torch (OpenMP conflict on macOS)
import numpy as np, torch, streamlit as st
torch.set_num_threads(1)
sys.path.insert(0, "src")
from rdkit import Chem
from rdkit.Chem import AllChem, Draw
from rdkit.Chem.Draw import rdMolDraw2D
from ensemble import Ensemble, NAMES, K

@st.cache_resource
def get(): return Ensemble()
E = get(); names = E.names
st.title("Chemical toxicity screening: Tox21 endpoints")
st.caption("6-model ensemble (XGBoost, Random Forest, 2 neural nets, 2 graph networks) with conformal prediction (target coverage 80%). "
           "A screening aid for prioritizing compounds, not a replacement for lab testing.")
smi = st.text_input("SMILES", "CC(=O)Oc1ccccc1C(=O)O")
R = E.predict(smi) if smi else None
if R is None: st.error("Enter a valid SMILES string."); st.stop()
mol, sim = R["mol"], R["similarity"]

c1, c2 = st.columns(2)
c1.image(Draw.MolToImage(mol, size=(350, 300)))
c2.metric("Max similarity to training set", f"{sim:.2f}")
c2.write("Applicability domain: " + ("**inside** (more reliable)" if sim >= 0.5 else "**outside / structurally unfamiliar**: accuracy is lower here (ROC-AUC about 0.77 vs 0.84 for familiar molecules)"))
n_unc = sum(l == "UNCERTAIN" for l in R["label"]); c2.metric("Endpoints flagged uncertain", f"{n_unc} / {K}")

st.subheader("Endpoint predictions")
st.dataframe([{"Endpoint": n, "Ensemble score": round(float(R["score"][i]), 3), "Call": R["label"][i],
               "Model disagreement": round(float(R["model_spread"][i]), 2)} for i, n in enumerate(names)], width="stretch")
st.caption("Call = conformal prediction: UNCERTAIN means both classes are plausible at the 80% level. Disagreement = spread of the 6 models' standardized scores.")
with st.expander("Per-model probabilities"):
    st.dataframe([{"Endpoint": n, **{m: round(float(R["per_model"][m][i]), 3) for m in NAMES}} for i, n in enumerate(names)], width="stretch")

st.subheader("Which substructures drive the prediction? (multi-task neural net)")
ep = st.selectbox("Endpoint", names); k = names.index(ep)
xt = torch.tensor(R["x"], requires_grad=True); E.mtl.eval(); E.mtl(xt)[0, k].backward()
imp = (xt.grad[0] * xt[0]).detach().numpy()[:2048]
bi = {}; AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048, bitInfo=bi); atom_w = np.zeros(mol.GetNumAtoms())
for bit, envs in bi.items():
    for (a, r) in envs:
        env = Chem.FindAtomEnvironmentOfRadiusN(mol, r, a) if r > 0 else []
        atoms = {a} if r == 0 else {mol.GetBondWithIdx(b).GetBeginAtomIdx() for b in env} | {mol.GetBondWithIdx(b).GetEndAtomIdx() for b in env}
        for at in atoms: atom_w[at] += imp[bit] / max(len(atoms), 1)
top = [int(i) for i in np.argsort(-atom_w)[:5] if atom_w[i] > 0]
d = rdMolDraw2D.MolDraw2DCairo(400, 320)
rdMolDraw2D.PrepareAndDrawMolecule(d, mol, highlightAtoms=top, highlightAtomColors={i: (1, 0.4, 0.4) for i in top}); d.FinishDrawing()
st.image(d.GetDrawingText()); st.caption("Red atoms push the selected endpoint's score up (gradient × input attribution of the multi-task network).")

st.subheader("Make it less toxic: suggested edits (model-predicted hypotheses)")
from suggest import suggest
Sg = suggest(E, smi, k=5)
if not Sg or not Sg["suggestions"]:
    st.info("No validated edit rule applies to this molecule (or every edit changes the structure too much).")
else:
    st.caption(f"Current mean risk across 12 endpoints: **{Sg['risk']:.2f}**. Each edit rule was checked against measured Tox21 matched pairs; "
               "suggestions are predictions from the ensemble, not lab results.")
    for x in Sg["suggestions"]:
        ev = x["evidence"]; a, b = st.columns([1, 2])
        a.image(Draw.MolToImage(Chem.MolFromSmiles(x["smiles"]), size=(220, 180)))
        b.write(f"**{x['rule']}**  \nPredicted mean risk {x['risk']:.2f} ({x['delta']:+.2f}), similarity {x['similarity']:.2f}, "
                f"{sum(l == 'UNCERTAIN' for l in x['label'])}/{K} endpoints uncertain.  \n"
                f"Measured evidence: in {ev.get('pairs', 0)} real Tox21 pairs this edit lowered toxicity in {ev.get('frac_less', 0):.0%} "
                f"and raised it in {ev.get('frac_more', 0):.0%}.")
