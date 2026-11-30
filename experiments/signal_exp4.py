import sys,os; H=os.path.dirname(os.path.abspath(__file__))+"/"; sys.path.insert(0,H+"sk")
exec(open(H+"signal_exp3.py").read().split('print("escalation')[0])
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import RidgeCV
E=pickle.load(open(H+"emb.pkl","rb")); Z=np.array([E[f] for f in d.files],np.float32); Z[~np.isfinite(Z)]=0
y=(inf["l"]-inf["s"])*1e5; yc=np.clip(y,*np.percentile(y,[1,99])); w=wu()
hand=[np.array([feats(d.D["s"][f],W[k]) for f in d.files]) for k in range(5)]
def cv(mk,X,yy):
    o=np.zeros(d.n)
    for k in range(5):
        tr=fold!=k; A=X(k); m=mk(); m.fit(A[tr],yy[tr]); o[~tr]=m.predict(A[~tr])
    return o
print("escalation 5 10 15 20 28 35 45%"); rep("wu",w); zs=lambda v:(v-v.mean())/v.std()
ridge=lambda: make_pipeline(StandardScaler(),PCA(64,random_state=0),RidgeCV(np.logspace(0,6,13)))
et=lambda: ET(400,min_samples_leaf=15,max_features=.3,n_jobs=4,random_state=0)
re=cv(ridge,lambda k:Z,yc); rep("ridge on internal features",re)
pcaZ=[PCA(40,random_state=0).fit(StandardScaler().fit_transform(Z)[fold!=k]).transform(StandardScaler().fit_transform(Z)) for k in range(5)]
e1=cv(et,lambda k:pcaZ[k],yc); rep("trees on internal features",e1)
e2=cv(et,lambda k:np.c_[hand[k],pcaZ[k]],yc); rep("trees on internal + box features",e2)
h=cv(et,lambda k:hand[k],yc); rep("trees on box features",h)
rep("wu + ridge internal",zs(w)+zs(re)); rep("wu + trees internal+box",zs(w)+zs(e2)); rep("wu + trees box",zs(w)+zs(h))
