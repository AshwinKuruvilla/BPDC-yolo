"""Quick check that YOLO26 runs (on the M1 GPU if there is one, otherwise the CPU)."""

from ultralytics import YOLO

from yolo_router.backends import best_device

model = YOLO("yolo26n.pt")  # downloads the weights on first run
results = model("https://ultralytics.com/images/bus.jpg", device=best_device(), verbose=False)

r = results[0]
print(f"Detected {len(r.boxes)} objects:")
for cls_id, conf in zip(r.boxes.cls.tolist(), r.boxes.conf.tolist()):
    print(f"  {r.names[int(cls_id)]:<10} {conf:.2f}")

r.save(filename="bus_annotated.jpg")
print("Saved annotated image to bus_annotated.jpg")
