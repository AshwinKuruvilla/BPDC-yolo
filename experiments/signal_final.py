from signal_sig import *
from signal_feats import classw
import json,os; H=os.path.dirname(os.path.abspath(__file__))+"/"
t=Data("tune"); W=classw(t.T)
def wu(d,allow=None):
    o=np.zeros(d.n)
    for i,f in enumerate(d.files):
        x=d.D["s"][f]; q=x.conf>=.1
        if allow is not None: q&=np.isin(x.cls,allow)
        c=x.conf[q].astype(float); o[i]=(W[x.cls[q]]*c*(1-c)).sum()
    return o
def ml(d): return np.array([((c>=.25)&(c<.5)).sum()+.5*((c>=.1)&(c<.25)).sum() for c in (d.D["s"][f].conf for f in d.files)])
m=t.map(["m"]*t.n); target=m-.02+.005; st=wu(t); best=None
for e in np.arange(.02,.6,.01):
    thr=np.quantile(st,1-e); p=np.where(st>=thr,"l","s"); a=t.map(p)
    if a>=target: best=(thr,np.mean(st>=thr),a); break
thr=best[0]; print(f"LOCKED on tuning: threshold {thr:.4f}, escalates {best[1]:.1%}, mAP {best[2]:.4f}, cost {C['s']+best[1]*C['l']:.1f} ms, always-m {m:.4f} @ {C['m']} (old score: 0.5089 @ 66.0)",flush=True)
json.dump({"W":W.tolist(),"thr":float(thr)},open(H+"wu_locked.json","w"))
def check(name,d,s,sc,th,boots=200):
    rng=np.random.default_rng(5); p=np.where(sc>=th,"l","s"); e=np.mean(sc>=th); cost=C["s"]+e*C["l"]; q=(cost-C["s"])/(C["m"]-C["s"]); r=d.map(p)
    mix=lambda: np.where(rng.random(d.n)<q,"m","s"); full=r-np.mean([d.map(mix()) for _ in range(10)])
    o=np.argsort(-(s+1e-6*rng.random(d.n)))[:int(round(e*d.n))]; old=np.array(["s"]*d.n,object); old[o]="l"; oldm=d.map(old)
    b1,b2=[],[]
    for _ in range(boots):
        i=rng.integers(0,d.n,d.n); a=d.map(p,i); b1.append(a-d.map(mix(),i)); b2.append(a-d.map(old,i))
    print(f"{name}: escalates {e:.1%}, cost {cost:.1f}, mAP {r:.4f} | always s {d.map(['s']*d.n):.4f} m {d.map(['m']*d.n):.4f}\n   vs random same-cost mix {full:+.4f} [{np.percentile(b1,2.5):+.4f},{np.percentile(b1,97.5):+.4f}]   vs mid_low at same cost {r-oldm:+.4f} [{np.percentile(b2,2.5):+.4f},{np.percentile(b2,97.5):+.4f}]",flush=True)
h=Data("hold"); check("COCO HOLDOUT",h,ml(h),wu(h),thr)
del h
v=Data("voc"); check("VOC (all 80 classes counted)",v,ml(v),wu(v),thr,120)
al=sorted(set(np.concatenate(v.T))); check("VOC (only its 20 classes counted)",v,ml(v),wu(v,al),thr,120)
