from signal_sig import *
def feats(det,w,names=False):
    """det: s detections; w: per-class weight (1/frequency, normalised)"""
    h,ww=det.image_shape; k=det.conf>=.02; c=det.conf[k].astype(float); z=det.cls[k]; x=det.xyxy[k]
    a=np.sqrt(np.clip((x[:,2]-x[:,0])*(x[:,3]-x[:,1]),0,None)/(h*ww)); W=w[z]; F={}
    u=c*(1-c)
    F["n"]=len(c); F["sum_u"]=u.sum(); F["sum_c"]=c.sum(); F["wu"]=(W*u).sum(); F["wc"]=(W*c).sum(); F["max_wu"]=(W*u).max() if len(c) else 0
    F["maxc"]=c.max() if len(c) else 0; F["mean_c25"]=c[c>=.25].mean() if (c>=.25).any() else 0
    for lo,hi in [(.02,.05),(.05,.1),(.1,.2),(.2,.3),(.3,.4),(.4,.5),(.5,.6),(.6,.7),(.7,.8),(.8,.9),(.9,1.01)]:
        q=(c>=lo)&(c<hi); F[f"h{lo}"]=q.sum(); F[f"wh{lo}"]=W[q].sum()
    for lo,hi in [(0,.05),(.05,.1),(.1,.2),(.2,.4),(.4,2)]:
        q=(a>=lo)&(a<hi); F[f"u_a{lo}"]=u[q].sum(); F[f"wu_a{lo}"]=(W*u)[q].sum()
    F["ncls"]=len(np.unique(z[c>=.25])); F["ncls05"]=len(np.unique(z[c>=.05]))
    # conflicts: different classes on the same spot
    kk=c>=.05; I=np.triu(box_iou(x[kk],x[kk]),1); df=z[kk][:,None]!=z[kk][None]
    F["cross"]=((I>.6)&df).sum(); F["wcross"]=((I>.6)&df*1*(W[kk][:,None]*np.minimum(c[kk][:,None],c[kk][None])>0)).sum()
    F["best_wu_cls"]=0
    if len(c):
        # per class: how unsure is the class's strongest evidence here
        F["best_wu_cls"]=sum(W[z==t][0]*c[z==t].max()*(1-c[z==t].max()) for t in np.unique(z))
        F["wmiss"]=sum(W[z==t][0]*(1-c[z==t].max())*c[z==t].max() for t in np.unique(z) if c[z==t].max()<.5)
    else: F["wmiss"]=0
    F["aspect"]=ww/h
    return F if names else np.array(list(F.values()),float)
def classw(T):
    N=np.bincount(np.concatenate(T),minlength=80).astype(float); w=1/np.maximum(N,5); return w/w.mean()
