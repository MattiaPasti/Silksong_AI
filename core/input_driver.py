# core/input_driver.py
import time
from pathlib import Path

# backend preferito per giochi Windows
try:
    import pydirectinput as pdi
    _USE_PDI = True
    pdi.PAUSE = 0  # no delay extra
except Exception:
    _USE_PDI = False

try:
    import yaml
except Exception:
    yaml = None

class InputDriver:
    def __init__(self, backend="pydirectinput", keymap=None, keymap_file=None):
        default = {
            "LEFT": "left", "RIGHT": "right", "UP": "up", "DOWN": "down",
            "JUMP": "z", "ATTACK": "x", "DASH": "c",
            "BIND": "a",
        }
        km = default.copy()

        if keymap_file:
            p = Path(keymap_file)
            if p.exists() and yaml is not None:
                try:
                    data = yaml.safe_load(p.read_text()) or {}
                    if isinstance(data, dict):
                        km.update(data)
                except Exception:
                    pass

        if keymap:
            km.update(keymap)

        self.keymap = km
        self.backend = backend

    def press_combo(self, keys: list[str], hold_ms: int):
        for k in keys:
            self._press(self.keymap[k])
        time.sleep(max(hold_ms, 0) / 1000.0)
        for k in reversed(keys):
            self._release(self.keymap[k])

    def _press(self, phys_key: str):
        if _USE_PDI:
            pdi.keyDown(phys_key)

    def _release(self, phys_key: str):
        if _USE_PDI:
            pdi.keyUp(phys_key)
