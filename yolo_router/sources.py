"""Where frames come from: a video file, a USB camera number, or the Raspberry Pi camera ("picam")."""

import cv2


class PiCamera:
    """Pi camera behind the same read()/get()/release() calls as cv2.VideoCapture.
    Needs the Pi's python3-picamera2 package. Not yet run on a real Pi."""

    def __init__(self, fps, size=(1280, 720)):
        from picamera2 import Picamera2
        self.cam, self.fps = Picamera2(), fps
        # picamera2's "RGB888" is stored in memory as BGR, which is what OpenCV and our models expect
        self.cam.configure(self.cam.create_video_configuration(main={"size": size, "format": "RGB888"},
                                                               controls={"FrameRate": fps}))
        self.cam.start()

    def read(self):
        return True, self.cam.capture_array("main")

    def get(self, prop):
        return self.fps if prop == cv2.CAP_PROP_FPS else 0

    def release(self):
        self.cam.stop()
        self.cam.close()


def open_source(source, fps=30):
    if source == "picam":
        return PiCamera(fps)
    cap = cv2.VideoCapture(int(source) if source.isdigit() else source)
    if not cap.isOpened():
        raise OSError(f"Could not open {source}")
    return cap
