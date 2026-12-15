import sys, copy, numpy as np; sys.path.insert(0,"src")
from mtl import *
from improve_split import make_split
from rdkit import Chem, RDLogger; from rdkit.Chem import AllChem, rdMolDescriptors, Descriptors
from rdkit.Avalon import pyAvalonTools
from sklearn.ensemble import ExtraTreesClassifier
RDLogger.DisableLog("rdApp.*")
D0=load(); mols=[Chem.MolFromSmiles(s) for s in D0["smiles"]]
mg3=AllChem.GetMorganGenerator(radius=3,fpSize=1024); ap=AllChem.GetAtomPairGenerator(fpSize=1024); tt=AllChem.GetTopologicalTorsionGenerator(fpSize=512)
ex=np.stack([np.concatenate([np.log1p(mg3.GetCountFingerprintAsNumPy(m)),np.log1p(ap.GetCountFingerprintAsNumPy(m)),np.log1p(tt.GetCountFingerprintAsNumPy(m)),
   np.array(list(pyAvalonTools.GetAvalonFP(m,512)),dtype=np.float32),np.array(rdMolDescriptors.MQNs_(m),dtype=np.float32)/10]) for m in mols]).astype(np.float32)
np.save("data/processed/extra_feats.npy",ex); print("extra feats",ex.shape,flush=True)
for sp in [0,1,2]:
    D=copy.copy(D0); D["split"]=make_split(D0,sp); tr=np.array(D["split"]["train"]); va=np.array(D["split"]["val"]); te=np.array(D["split"]["test"])
    Xr=build_features(D,"rich"); Xp=np.concatenate([Xr,ex],1)
    for name,X in [("rich",Xr),("rich+extra",Xp)]:
        r1=train(D,X,0,aux=False); r2=train(D,X,0)
        pv,pt=np.zeros((len(va),12)),np.zeros((len(te),12))
        for t in range(12):
            m=D["mask"][tr,t]>0; e=ExtraTreesClassifier(300,class_weight="balanced_subsample",n_jobs=-1,random_state=0).fit(X[tr][m],D["Y"][tr,t][m]); pv[:,t]=e.predict_proba(X[va])[:,1]; pt[:,t]=e.predict_proba(X[te])[:,1]
        f=lambda v,t_: np.nanmean(evaluate(D,v,t_)["roc"])
        print(f"split{sp} {name:11s} NN {f(r1['val'][:,:12],r1['test'][:,:12]):.3f}  MTL {f(r2['val'][:,:12],r2['test'][:,:12]):.3f}  ET {f(pv,pt):.3f}",flush=True)
