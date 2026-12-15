import sys; sys.path.insert(0,"src")
from mtl import *
D=load(); Xr=build_features(D,"rich"); S=[0,1,2,3,4]
cfgs={"single":dict(aux=False),"conv":{},
 "adapt eta5 (old)":dict(adaptive=True),
 "adapt eta1 floor.2 warm5":dict(adaptive=True,eta=1.0,wmin=0.2,warmup=5),
 "adapt eta0.5 floor.3 warm5":dict(adaptive=True,eta=0.5,wmin=0.3,warmup=5),
 "adapt eta2 floor.1 warm10":dict(adaptive=True,eta=2.0,wmin=0.1,warmup=10)}
for n,kw in cfgs.items():
    v=[];t=[]
    for sd in S:
        r=train(D,Xr,sd,**kw); m=evaluate(D,r['val'],r['test']); v.append(r['best_val']); t.append(np.nanmean(m['roc']))
    print(f"{n:28s} VAL {np.mean(v):.4f}  test {np.mean(t):.4f}±{np.std(t):.4f}",flush=True)
