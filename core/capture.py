# core/capture.py
import numpy as np
from mss import mss

class ScreenCapture:
    def __init__(self, window_title: str | None = None, box: dict | None = None, keep_bgra: bool = False):
        self.sct = mss()
        self.box = box or {"top": 0, "left": 0, "width": 1920, "height": 1080}
        self.keep_bgra = keep_bgra

    def grab(self) -> np.ndarray:
        shot = self.sct.grab(self.box)               # mss.base.ScreenShot
        # buffer -> ndarray senza copie inutili
        arr = np.frombuffer(shot.bgra, dtype=np.uint8)
        arr = arr.reshape(shot.height, shot.width, 4)  # BGRA
        if self.keep_bgra:
            return arr
        return arr[:, :, :3]  # BGR (come prima)
