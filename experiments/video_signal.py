import sys, copy, pickle; sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
import numpy as np
from yolo_router import load_config
from yolo_router.evaluate import pseudo_labels, match
from yolo_router.router import features, score
from yolo_router.backends import CachedBackend
from yolo_router.video_router import VideoRouter
from tune_video import map_of
cfg=load_config("mac"); rc=cfg["router"]; R="./runs/eval/video_"
clips={k:pseudo_labels(pickle.load(open(R+k+".pkl","rb")),"x",.5) for k in ["simple","cluttered","lab_trial"]}
P={k:{m:[(match(d.xyxy,d.cls,d.conf,*c["gt"][f]),d.conf,d.cls) for f in c["files"] for d in [c["dets"][m][f]]] for m in "sml"} for k,c in clips.items()}
G={k:[c["gt"][f][1] for f in c["files"]] for k,c in clips.items()}
def ev(picks): return map_of([([P[k][("l" if b else "s")][i] for i,b in enumerate(picks[k])],G[k]) for k in picks])
sc={n:{k:np.array([score(features(c["dets"]["s"][f],rc),{**rc,"score":n}) for f in c["files"]]) for k,c in clips.items()} for n in ["mid_low","rare_unsure"]}
rng=np.random.default_rng(0)
print("A) Which frames get l? same share of l frames in every clip, no tracking. agreement with x")
for nm in list(clips)+["ALL"]:
    ks=list(clips) if nm=="ALL" else [nm]
    print(nm,"always s %.3f m %.3f l %.3f"%tuple(map_of([(P[k][m],G[k]) for k in ks]) for m in "sml"), "| x objects/frame %.1f classes %d"%(np.mean([len(t) for k in ks for t in G[k]]),len(set(np.concatenate([t for k in ks for t in G[k]])))))
    for q in [.1,.2,.33]:
        per={k:(np.arange(len(G[k]))%round(1/q))==0 for k in ks}
        rnd=[ev({k:rng.random(len(G[k]))<q for k in ks}) for _ in range(8)]
        o=[ev({k:np.argsort(np.argsort(-(sc[n][k]+1e-6*rng.random(len(G[k])))))<q*len(G[k]) for k in ks}) for n in sc]
        print(f"   l on {q:.0%}: every {round(1/q)}th {ev(per):.3f} | random {np.mean(rnd):.3f} (sd {np.std(rnd):.3f}) | mid_low {o[0]:.3f} | rare_unsure {o[1]:.3f}",flush=True)
print("\nB) Live router replay, 30 FPS (33.3 ms), Hailo chip ms + CPU overhead; all 3 clips")
chip={"n":1000/234,"s":8.,"m":17.,"l":1000/42.9}
def run(o,**kw):
    cc=copy.deepcopy(cfg); cc["profiles"]["video"]["target_fps"]=30; cc["costs_ms"]={m:v+o for m,v in chip.items()}; cc["video_router"].update(time_source="config",**kw)
    rs,lg=[],[]
    for k,c in clips.items():
        r=VideoRouter(cc,CachedBackend(cc,c)); A,B=[],[]
        for f in c["files"]:
            d=r.step(f,out_conf=.001); A.append((match(d.xyxy,d.cls,d.conf,*c["gt"][f]),d.conf,d.cls)); B.append(c["gt"][f][1])
        rs.append((A,B)); lg+=r.log
    return map_of(rs),np.mean([e["big"] for e in lg]),np.mean([e["spent_ms"] for e in lg]),max(e["lag_ms"] for e in lg)
INF=float("inf"); allr=np.concatenate(list(sc["rare_unsure"].values())); allm=np.concatenate(list(sc["mid_low"].values()))
for o in [10,15,20]:
    print(f"overhead {o}: s {chip['s']+o:.0f} m {chip['m']+o:.0f} l {chip['l']+o:.0f} ms -> "+", ".join(f"always-{m} {'fits' if chip[m]+o<=33.34 else 'NO'}" for m in 'sml'))
    for carry in [0,10]:
        for nm,kw in [("every time credit allows (no signal)",dict(trigger=-1,refresh_frames=INF)),("mid_low top 20%",dict(score="mid_low",trigger=float(np.quantile(allm,.8)),refresh_frames=INF)),("rare_unsure top 20%",dict(score="rare_unsure",trigger=float(np.quantile(allr,.8)),refresh_frames=INF)),("mid_low 8 + refresh 10 (current)",dict(score="mid_low",trigger=8,refresh_frames=10))]:
            a,b,ms,lag=run(o,carry_frames=carry,**kw); print(f"   tracking {'on ' if carry else 'off'} {nm:<38} agree {a:.3f}  l on {b:.0%}  {ms:.1f} ms  max lag {lag:.0f}",flush=True)
