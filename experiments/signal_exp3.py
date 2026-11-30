import sys,os; H=os.path.dirname(os.path.abspath(__file__))+"/"; sys.path.insert(0,H+"sk")
from signal_feats import *
from sklearn.ensemble import ExtraTreesRegressor as ET
d=Data("tune"); base,inf=pickle.load(open(H+"inf_tune.pkl","rb")); fr=np.load(H+"frontier_tune.npy")
rng=np.random.default_rng(0); fold=rng.permutation(d.n)%5; tri=np.arange(d.n)
def curve(score,big="l",es=(.05,.1,.15,.2,.28,.35,.45)):
    o=[]
    for e in es:
        k=int(e*d.n); p=np.array(["s"]*d.n,object); p[np.argsort(-score,kind="stable")[:k]]=big
        o.append(d.map(p)-np.interp(C["s"]+e*C[big],fr[:,0],fr[:,1]))
    return o
def rep(name,score,big="l"): print(f"{name:<40}->{big} "+" ".join(f"{g:+.4f}" for g in curve(score,big)),flush=True)
W=[classw([d.T[i] for i in tri[fold!=k]]) for k in range(5)]     # weights never see the image's own fold
def wu(alpha=1.,a=1.,b=1.,floor=.02,agg="sum",area=0.):
    o=np.zeros(d.n)
    for i,f in enumerate(d.files):
        t=d.D["s"][f]; q=t.conf>=floor; c=t.conf[q].astype(float); z=t.cls[q]
        if not len(c): continue
        v=W[fold[i]][z]**alpha*c**a*(1-c)**b
        if area:
            x=t.xyxy[q]; ar=np.sqrt((x[:,2]-x[:,0])*(x[:,3]-x[:,1])/(t.image_shape[0]*t.image_shape[1])); v=v*(1+area*(ar<.2))
        o[i]=v.sum() if agg=="sum" else sum(v[z==k].max() for k in np.unique(z)) if agg=="clsmax" else sum(v[z==k].sum()**.5 for k in np.unique(z))
    return o+1e-9*rng.random(d.n)
print("escalation 5 10 15 20 28 35 45% : mAP above same-cost random frontier. Weights are out-of-fold.")
rep("wu",wu())
for kw in [dict(alpha=0),dict(alpha=.5),dict(alpha=.75),dict(alpha=1.25),dict(floor=.1),dict(floor=.05),dict(a=.5),dict(a=2),dict(b=2),dict(b=.5),dict(agg="clsmax"),dict(area=1.)]: rep("wu "+str(kw),wu(**kw))
rep("wu",wu(),"m")
E=pickle.load(open(H+"emb.pkl","rb")) if os.path.exists(H+"emb.pkl") else None
print("embeddings ready:",E is not None)
