import sys, pickle, os; sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
import numpy as np
from yolo_router import load_config
from yolo_router.evaluate import match, box_iou
from yolo_router.detections import Detections
cfg=load_config("mac"); C=cfg["costs_ms"]; rc=cfg["router"]
SETS={"tune":["coco_500_seed0","coco_500_seed1_test","coco_2000_seed2_final"],"hold":["coco_2000_seed3_holdout"],"voc":["voc07_4952_seed0"]}
def wbf(a,b,iou=.6,wa=1.,wb=2.):
    """Fuse two models' boxes: same class, overlapping -> weighted average; unmatched kept, down-weighted."""
    P=np.r_[a.xyxy,b.xyxy]; K=np.r_[a.conf*wa,b.conf*wb]; L=np.r_[a.cls,b.cls]; src=np.r_[np.zeros(len(a)),np.ones(len(b))]
    order=np.argsort(-K); used=np.zeros(len(K),bool); I=box_iou(P,P)*(L[:,None]==L[None]); X,Y,Z=[],[],[]
    for i in order:
        if used[i]: continue
        used[i]=True
        j=np.flatnonzero((I[i]>iou)&~used&(src!=src[i]))
        g=[i]
        if len(j): j=j[np.argmax(K[j])]; used[j]=True; g.append(j)
        w=K[g]; X.append((P[g]*w[:,None]).sum(0)/w.sum()); Y.append(w.sum()/(wa+wb)); Z.append(L[i])
    return Detections(np.array(X,np.float32).reshape(-1,4),np.array(Y,np.float32),np.array(Z,int),a.names,"f",0.,a.image_shape)
class Data:
    def __init__(s,name):
        pk=[pickle.load(open(f"./runs/eval/{p}.pkl","rb")) for p in SETS[name]]
        s.files=[f for c in pk for f in c["files"]]; s.gt={k:v for c in pk for k,v in c["gt"].items()}
        s.D={m:{k:v for c in pk for k,v in c["dets"][m].items()} for m in "nsmlx"}
        s.D["sl"]={f:wbf(s.D["s"][f].above(.01),s.D["l"][f].above(.01)) for f in s.files}
        s.D["sm"]={f:wbf(s.D["s"][f].above(.01),s.D["m"][f].above(.01),wb=1.5) for f in s.files}
        s.parts={m:[(match(d.xyxy,d.cls,d.conf,*s.gt[f]),d.conf,d.cls) for f in s.files for d in [s.D[m][f]]] for m in s.D}
        s.T=[s.gt[f][1] for f in s.files]; s.n=len(s.files)
    def map(s,picks,idx=None):
        from ultralytics.utils.metrics import ap_per_class
        idx=range(s.n) if idx is None else idx; ch=[s.parts[picks[i]][i] for i in idx]
        return ap_per_class(np.concatenate([c[0] for c in ch]),np.concatenate([c[1] for c in ch]),np.concatenate([c[2] for c in ch]),np.concatenate([s.T[i] for i in idx]))[5].mean()
def influence(dat,ref="s"):
    """first-order effect of every image on mAP for each model, against the ref model's PR curves"""
    cls=np.concatenate(dat.T); N=np.bincount(cls,minlength=80); active=np.flatnonzero(N)
    tp=np.concatenate([p[0] for p in dat.parts[ref]]); cf=np.concatenate([p[1] for p in dat.parts[ref]]); k=np.concatenate([p[2] for p in dat.parts[ref]])
    out={m:np.zeros(dat.n) for m in dat.parts}
    own={m:(np.concatenate([np.full(len(p[1]),i) for i,p in enumerate(dat.parts[m])]),np.concatenate([p[0] for p in dat.parts[m]]),np.concatenate([p[1] for p in dat.parts[m]]),np.concatenate([p[2] for p in dat.parts[m]])) for m in dat.parts}
    for c in active:
        sel=k==c; o=np.argsort(-cf[sel]); cs=cf[sel][o]; t=tp[sel][o].astype(float)
        rank=np.arange(1,len(cs)+1)[:,None]; cum=t.cumsum(0)
        harm=np.vstack([np.cumsum((t*cum/rank**2)[::-1],0)[::-1],np.zeros((1,10))]); gain=np.vstack([np.cumsum((t*(1/rank-cum/rank**2))[::-1],0)[::-1],np.zeros((1,10))])
        prec=np.vstack([np.ones((1,10)),cum/rank])
        for m,(im,T,F,K) in own.items():
            q=K==c
            if not q.any(): continue
            r=np.searchsorted(-cs,-F[q]); v=np.where(T[q],prec[r]+gain[r],-harm[r]).mean(1)/N[c]/len(active)
            np.add.at(out[m],im[q],v)
    return out
