import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))+"/sk")
from signal_feats import *
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor as GB, ExtraTreesRegressor as ET
H=os.path.dirname(os.path.abspath(__file__))+"/"
d=Data("tune"); base,inf=pickle.load(open(H+"inf_tune.pkl","rb")); fr=np.load(H+"frontier_tune.npy")
big="l"; y=(inf[big]-inf["s"])*1e5; rng=np.random.default_rng(0)
def rep(name,score):
    o=[]
    for e in [.05,.1,.15,.2,.28,.35,.45]:
        k=int(e*d.n); p=np.array(["s"]*d.n,object); p[np.argsort(-score,kind="stable")[:k]]=big
        cost=C["s"]+e*C[big]; o.append(d.map(p)-np.interp(cost,fr[:,0],fr[:,1]))
    print(f"{name:<30} rho {spearmanr(score,y)[0]:+.3f}  "+" ".join(f"{g:+.4f}" for g in o),flush=True)
print("cols: escalation 5 10 15 20 28 35 45%; value = mAP above same-cost random frontier")
w0=classw(d.T)
F=[feats(d.D["s"][f],w0,True) for f in d.files]; nm=list(F[0]); X=np.array([[f[k] for k in nm] for f in F],float)
ml=np.array([((c>=.25)&(c<.5)).sum()+.5*((c>=.1)&(c<.25)).sum() for c in (d.D["s"][f].conf for f in d.files)])
rep("mid_low (current)",ml+1e-6*rng.random(d.n)); rep("ORACLE",y)
for k in ["sum_u","wu","max_wu","best_wu_cls","wmiss","ncls05","cross","n"]: rep(k,X[:,nm.index(k)]+1e-9*rng.random(d.n))
fold=rng.permutation(d.n)%5
def cv(mk,Xfun,yy):
    o=np.zeros(d.n)
    for k in range(5):
        tr=fold!=k; A=Xfun(tr); m=mk(); m.fit(A[tr],yy[tr]); o[~tr]=m.predict(A[~tr])
    return o
def Xf(tr):
    w=classw([d.T[i] for i in np.flatnonzero(tr)])          # class weights from training folds only
    return np.array([feats(d.D["s"][f],w) for f in d.files])
cache={k:Xf(fold!=k) for k in range(5)}
g=lambda tr: cache[next(k for k in range(5) if (fold!=k)[0]==tr[0] and np.array_equal(fold!=k,tr))]
yc=np.clip(y,*np.percentile(y,[1,99]))
for nme,mk in [("GB shallow",lambda:GB(max_iter=150,learning_rate=.03,max_leaf_nodes=6,min_samples_leaf=60,l2_regularization=10)),("ExtraTrees",lambda:ET(400,min_samples_leaf=15,max_features=.4,n_jobs=4,random_state=0))]:
    for lab,yy in [("raw gain",y),("clipped gain",yc),("rank gain",np.argsort(np.argsort(y))/d.n)]:
        o=cv(mk,g,yy); rep(f"{nme} {lab}",o); pickle.dump(o,open(H+f"oof_{nme}_{lab}.pkl".replace(" ","_"),"wb"))
