"""Runs several Ultralytics Hailo exports on ONE Hailo chip (Raspberry Pi 5 + AI HAT+ 2).

Why this exists: Ultralytics' own Hailo backend opens the chip (VDevice) separately for every model and
keeps it active. The router needs s and l loaded together, so here every model shares one VDevice and
HailoRT's scheduler takes turns between them. Ultralytics still does the pre-processing and turns the
chip's raw outputs into boxes, so results match `YOLO("yolo26s_hailo_model")`.

STATUS: tested only against a fake chip (tests/test_pi_ready.py). NOT yet run on real hardware.
"""

import threading

import numpy as np

TIMEOUT_MS = 10_000
_lock = threading.Lock()
_vdevice = None


def shared_vdevice():
    """The one connection to the chip, opened on first use."""
    global _vdevice
    with _lock:
        if _vdevice is None:
            from hailo_platform import HailoSchedulingAlgorithm, VDevice
            params = VDevice.create_params()
            params.scheduling_algorithm = HailoSchedulingAlgorithm.ROUND_ROBIN
            _vdevice = VDevice(params)
        return _vdevice


def install(arch="hailo8l"):
    """Make Ultralytics use the shared-chip version when it loads a *_hailo_model folder."""
    from pathlib import Path

    from ultralytics.nn.autobackend import AutoBackend
    from ultralytics.nn.backends.hailo import HailoBackend as UltralyticsHailo

    class SharedHailo(UltralyticsHailo):
        def load_model(self, weight):
            from hailo_platform import HEF, FormatType
            hef_file = next(Path(weight).rglob("*.hef"), None)
            if hef_file is None:
                raise FileNotFoundError(f"No .hef file in {weight}. Copy the whole *_hailo_model folder to the Pi.")
            self.apply_metadata(self.read_metadata(hef_file))
            got = self.metadata.get("hailo_arch")
            if got != arch:
                raise ValueError(f"{weight} was compiled for {got!r}, not {arch}. Re-export with name={arch}.")
            if self.metadata.get("nms", False):
                raise ValueError(f"{weight} has on-chip NMS, so its confidence cut-off is fixed. Use a YOLO26 export.")
            hef = HEF(str(hef_file))
            self.input_info = hef.get_input_vstream_infos()[0]
            self.output_infos = hef.get_output_vstream_infos()
            infer = shared_vdevice().create_infer_model(str(hef_file))
            infer.set_batch_size(1)
            infer.input().set_format_type(FormatType.UINT8)
            for o in self.output_infos:
                infer.output(o.name).set_format_type(FormatType.FLOAT32)
            self._shapes = {o.name: tuple(infer.output(o.name).shape) for o in self.output_infos}
            self._ctx = infer.configure()
            self.model = self._ctx.__enter__()
            self._infer = infer          # keep alive
            self._anchors = None

        def forward(self, im):
            frame = (im.permute(0, 2, 3, 1).cpu().numpy() * 255).round().clip(0, 255).astype(np.uint8)
            if len(frame) != 1:
                raise ValueError("The Hailo backend runs one image at a time")
            buffers = {k: np.empty(s, dtype=np.float32) for k, s in self._shapes.items()}
            bindings = self.model.create_bindings(output_buffers=buffers)
            bindings.input().set_buffer(np.ascontiguousarray(frame[0]))
            self.model.wait_for_async_ready(timeout_ms=TIMEOUT_MS)
            self.model.run_async([bindings]).wait(TIMEOUT_MS)
            return self._decode_raw([buffers[o.name][None] for o in self.output_infos])

        def __del__(self):
            ctx = getattr(self, "_ctx", None)
            if ctx is not None:
                ctx.__exit__(None, None, None)

    AutoBackend._BACKEND_MAP["hailo"] = SharedHailo
