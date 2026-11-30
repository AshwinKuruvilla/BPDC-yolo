"""Pi-readiness tests that need no Pi:  python -m unittest tests.test_pi_ready -v

The fake chip allows ONE connection and runs the real .pt weights to produce the raw outputs a compiled
model would. That checks our code path, NOT real HailoRT, quantisation or speed.
"""

import copy
import sys
import tempfile
import types
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
STATE = {"open": 0, "calls": []}


def fake_hailo():
    import torch
    from ultralytics import YOLO

    class VDevice:
        @staticmethod
        def create_params():
            return types.SimpleNamespace()

        def __init__(self, params=None):
            if STATE["open"]:
                raise RuntimeError("HAILO_OUT_OF_PHYSICAL_DEVICES")
            STATE["open"] += 1
            assert getattr(params, "scheduling_algorithm", None) == "RR", "scheduler must be on to share the chip"

        def create_infer_model(self, path):
            return Infer(Path(path).stem)

    class Infer:
        def __init__(self, name):
            self.name, self.net = name, YOLO(str(ROOT / f"{name}.pt")).model.float().eval()
            self.fmt = {}

        def set_batch_size(self, n):
            assert n == 1

        def input(self):
            return types.SimpleNamespace(set_format_type=lambda t: self.fmt.__setitem__("in", t))

        def output(self, name):
            return types.SimpleNamespace(shape=SHAPES[name], set_format_type=lambda t: self.fmt.__setitem__(name, t))

        def configure(self):
            assert self.fmt["in"] == "U8" and all(self.fmt[k] == "F32" for k in SHAPES)
            return Ctx(self)

    class Ctx:
        def __init__(self, m):
            self.m = m

        def __enter__(self):
            return Configured(self.m)

        def __exit__(self, *a):
            pass

    class Configured:
        def __init__(self, m):
            self.m = m

        def create_bindings(self, output_buffers):
            b = types.SimpleNamespace(out=output_buffers, buf=None)

            def put(x):
                assert x.shape == (640, 640, 3) and x.dtype == np.uint8, (x.shape, x.dtype)
                b.buf = x
            b.input = lambda: types.SimpleNamespace(set_buffer=put)
            return b

        def wait_for_async_ready(self, timeout_ms):
            pass

        def run_async(self, bindings):
            STATE["calls"].append(self.m.name)
            b, raw, hooks = bindings[0], {}, []
            head = self.m.net.model[-1]
            for j, branch in enumerate((head.cv2, head.cv3)):
                for i in range(3):
                    hooks.append(branch[i][2].register_forward_hook(
                        lambda mod, inp, out, k=f"o{j * 3 + i}": raw.__setitem__(k, out)))
            x = torch.from_numpy(b.buf.copy()).permute(2, 0, 1)[None].float() / 255
            with torch.no_grad():
                self.m.net(x)
            [h.remove() for h in hooks]
            for k, v in raw.items():
                b.out[k][...] = v[0].permute(1, 2, 0).numpy()
            return types.SimpleNamespace(wait=lambda ms: None)

    SHAPES = {f"o{j * 3 + i}": (s, s, c) for j, c in enumerate((4, 80)) for i, s in enumerate((80, 40, 20))}

    class HEF:
        def __init__(self, p):
            pass

        def get_input_vstream_infos(self):
            return [types.SimpleNamespace(name="in", shape=(640, 640, 3))]

        def get_output_vstream_infos(self):
            return [types.SimpleNamespace(name=k) for k in SHAPES]

    return types.SimpleNamespace(VDevice=VDevice, HEF=HEF, FormatType=types.SimpleNamespace(UINT8="U8", FLOAT32="F32"),
                                 HailoSchedulingAlgorithm=types.SimpleNamespace(ROUND_ROBIN="RR"))


class PiReady(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import cv2
        from ultralytics import YOLO

        from yolo_router import load_config, make_detector
        sys.modules["hailo_platform"] = fake_hailo()
        cls.tmp = Path(tempfile.mkdtemp())
        names = YOLO(str(ROOT / "yolo26s.pt")).names
        cls.cfg = load_config("pi")
        for m in "sl":
            d = cls.tmp / f"yolo26{m}_hailo_model"
            d.mkdir()
            (d / f"yolo26{m}.hef").write_bytes(b"fake")
            import yaml
            (d / "metadata.yaml").write_text(yaml.safe_dump({
                "task": "detect", "stride": 32, "batch": 1, "imgsz": [640, 640], "names": dict(names), "channels": 3,
                "end2end": False, "args": {}, "hailo_arch": "hailo10h", "nms": False}))
            cls.cfg["models"][m] = str(d)
        cls.hailo = make_detector(cls.cfg)
        ref = copy.deepcopy(load_config("mac"))
        ref["device"], ref["models"] = "cpu", {m: str(ROOT / f"yolo26{m}.pt") for m in "sl"}
        cls.ref = make_detector(ref)
        cls.img = cv2.imread(str(ROOT / "bus.jpg"))

    def test_1_both_models_share_one_connection(self):
        for m in ("s", "l", "s", "l"):
            self.hailo.detect(self.img, m)
        self.assertEqual(STATE["open"], 1)
        self.assertEqual({"yolo26s", "yolo26l"}, set(STATE["calls"]))

    def test_2_boxes_match_the_normal_path(self):
        from yolo_router.evaluate import box_iou
        import cv2
        sq = cv2.copyMakeBorder(self.img, 0, 0, 0, max(0, self.img.shape[0] - self.img.shape[1]),
                                cv2.BORDER_CONSTANT, value=(114, 114, 114))   # square: same padding on both paths
        for m in "sl":
            a, b = self.ref.detect(sq, m, conf=0.25), self.hailo.detect(sq, m, conf=0.25)
            self.assertEqual(len(a), len(b))
            j = box_iou(a.xyxy, b.xyxy).argmax(1)
            self.assertTrue((a.cls == b.cls[j]).all())
            self.assertLess(np.abs(a.xyxy - b.xyxy[j]).max(), 1.0)
            self.assertLess(np.abs(a.conf - b.conf[j]).max(), 0.01)

    def test_3_low_confidence_boxes_reach_the_router(self):
        self.assertLess(self.hailo.detect(self.img, "s", conf=0.01).conf.min(), 0.1)

    def test_4_photo_router(self):
        from yolo_router.router import Router
        for thr, want in ((-1, "l"), (1e9, None)):
            c = copy.deepcopy(self.cfg)
            c["router"]["levels"] = [{"threshold": thr, "model": "l"}]
            self.assertEqual(Router(c, self.hailo).route(self.img).extra["escalated_to"], want)

    def test_5_video_router_without_a_cost_table(self):
        from yolo_router.video_router import VideoRouter
        r = VideoRouter(self.cfg, self.hailo)
        self.assertAlmostEqual(r.budget_ms, 1000 / 30)
        with self.assertRaises(RuntimeError):
            r.step(self.img)
        r.warmup()
        r.reset()
        for _ in range(3):
            r.step(self.img)
        self.assertEqual(len(r.log), 3)

    def test_6_wrong_exports_are_refused(self):
        import yaml
        for bad in ({"hailo_arch": "hailo8l", "nms": False}, {"hailo_arch": "hailo10h", "nms": True}):
            d = Path(tempfile.mkdtemp()) / "yolo26s_hailo_model"
            d.mkdir()
            (d / "yolo26s.hef").write_bytes(b"x")
            (d / "metadata.yaml").write_text(yaml.safe_dump({"task": "detect", "names": {0: "a"}, "args": {}, **bad}))
            c = copy.deepcopy(self.cfg)
            c["models"]["s"] = str(d)
            from yolo_router import make_detector
            with self.assertRaises(ValueError):
                make_detector(c).detect(self.img, "s")

    def test_7_bands_come_from_the_config(self):
        from yolo_router.router import features
        d = self.hailo.detect(self.img, "s", conf=0.01)
        self.assertEqual(features(d, {"bands": {"sure": 2, "mid": 0.0, "low": 0.0}})["n_mid"], len(d))

    def test_8_pi_camera_wrapper(self):
        class Cam:
            def create_video_configuration(self, **k): return k
            def configure(self, c): self.c = c
            def start(self): pass
            def stop(self): pass
            def close(self): pass
            def capture_array(self, n): return np.zeros((720, 1280, 3), np.uint8)
        sys.modules["picamera2"] = types.SimpleNamespace(Picamera2=Cam)
        from yolo_router.sources import open_source
        cap = open_source("picam", 30)
        self.assertEqual(cap.read()[1].shape, (720, 1280, 3))
        cap.release()


if __name__ == "__main__":
    unittest.main()
