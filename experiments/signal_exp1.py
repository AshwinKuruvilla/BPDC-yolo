from signal_sig import *
d=Data("tune"); print("n",d.n)
base={m:d.map([m]*d.n) for m in ["n","s","m","l","x","sl","sm"]}; print({k:round(v,4) for k,v in base.items()})
inf=influence(d,"s"); pickle.dump((base,inf),open(__file__[:-7]+"inf_tune.pkl","wb"))
rng=np.random.default_rng(0)
# random-mix frontier from single models (cost -> mAP), convex hull segments n-s, s-m, m-l, l-x
fr=[]
for a,b in [("n","s"),("s","m"),("m","l"),("l","x")]:
    for q in [0,.25,.5,.75,1]:
        fr.append(((1-q)*C[a]+q*C[b],np.mean([d.map(np.where(rng.random(d.n)<q,b,a)) for _ in range(3)])))
fr=np.array(sorted(fr)); np.save(__file__[:-7]+"frontier_tune.npy",fr); print(np.round(fr,4).tolist())
def rep(name,score,big,first="s"):
    out=[]
    for e in [.1,.2,.3,.4,.5]:
        k=int(e*d.n); p=np.array([first]*d.n,object); p[np.argsort(-score,kind="stable")[:k]]=big
        cost=C[first]+e*C[{"sl":"l","sm":"m"}.get(big,big)]; out.append((cost,d.map(p)-np.interp(cost,fr[:,0],fr[:,1])))
    print(f"{name:<34}->{big:<3}"+" ".join(f"{c:5.0f}ms {g:+.4f}" for c,g in out))
def mid_low(f):
    c=d.D["s"][f].conf; return ((c>=.25)&(c<.5)).sum()+.5*((c>=.1)&(c<.25)).sum()
ml=np.array([mid_low(f) for f in d.files])
print("gap to random frontier at escalation 10..50%:")
for b in ["m","l","sm","sl"]:
    rep("random",rng.random(d.n),b); rep("mid_low (current)",ml+1e-6*rng.random(d.n),b); rep("ORACLE (true gain)",inf[b]-inf["s"],b)
