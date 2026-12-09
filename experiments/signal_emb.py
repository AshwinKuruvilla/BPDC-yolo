import sys, pickle; sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
import numpy as np, cv2, torch
from pathlib import Path
from ultralytics import YOLO
y=YOLO("./yolo26s.pt"); y.predict(np.zeros((640,640,3),np.uint8),device="mps",verbose=False)
net=y.predictor.model.backend.model; buf={}
def pre(mod,inp): buf["f"]=[t.detach() for t in inp[0]]
net.model[-1].register_forward_pre_hook(pre)
net.model[9].register_forward_hook(lambda m,i,o: buf.__setitem__("b",o.detach()))
R="./runs/eval/"; coco=Path("~/datasets/coco/val2017").expanduser(); voc=Path("~/datasets/voc2007/VOCdevkit/VOC2007/JPEGImages").expanduser()
out={}
for p,d in [("coco_500_seed0",coco),("coco_500_seed1_test",coco),("coco_2000_seed2_final",coco),("coco_2000_seed3_holdout",coco),("voc07_4952_seed0",voc)]:
    for f in pickle.load(open(R+p+".pkl","rb"))["files"]:
        y.predict(cv2.imread(str(d/f)),device="mps",conf=.25,verbose=False)
        out[f]=torch.cat([t[0].mean((1,2)) for t in buf["f"]]+[t[0].amax((1,2)) for t in buf["f"]]+[buf["b"][0].mean((1,2))]).cpu().numpy().astype(np.float16)
    print(p,len(out),out[f].shape,flush=True)
pickle.dump(out,open(sys.argv[1],"wb"))
