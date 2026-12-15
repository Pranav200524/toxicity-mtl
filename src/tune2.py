import sys; sys.path.insert(0,"src")
from mtl import *
D=load(); Xr=build_features(D,"rich"); S=[0,1,2]
cfgs={"single lr3e-4":dict(aux=False,lr=3e-4),"conv lr3e-4":dict(lr=3e-4),
 "adapt eta1 f.2 w0":dict(adaptive=True,eta=1.0,wmin=0.2,lr=3e-4),
 "adapt eta2 f.1 w0":dict(adaptive=True,eta=2.0,wmin=0.1,lr=3e-4),
 "adapt eta1 f.2 w0 aux.5":dict(adaptive=True,eta=1.0,wmin=0.2,lr=3e-4,aux_w0=0.5)}
for n,kw in cfgs.items():
    v=[];t=[];e=[]
    for sd in S:
        r=train(D,Xr,sd,epochs=80,**kw); m=evaluate(D,r['val'],r['test']); v.append(r['best_val']); t.append(np.nanmean(m['roc'])); e.append(r['epochs'])
    print(f"{n:26s} VAL {np.mean(v):.4f} test {np.mean(t):.4f} epochs {np.mean(e):.0f}",flush=True)
