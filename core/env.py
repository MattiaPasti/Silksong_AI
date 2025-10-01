# core/env.py
import os
import time
import numpy as np
import gymnasium as gym
from gymnasium import spaces
import cv2  # <— aggiunto: usiamo il clock di OpenCV per armare la finestra

from core.moveset import Moveset, ActionID
from core.input_driver import InputDriver
from core.capture import ScreenCapture
from core.recognizer import Recognizer
from core.rewards import Rewarder, load_reward_cfg

# Hotkey pausa (opzionale)
try:
    import keyboard as kb
    _KB_OK = True
except Exception:
    _KB_OK = False

PAUSE_KEY = 'f12'
PAUSE_DEBOUNCE_S = 0.25
STICKY_HOLD_S = 0.60  # per quanto teniamo premuto LEFT/RIGHT

class SilksongEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(
        self,
        moveset: Moveset,
        input_driver: InputDriver,
        capture: ScreenCapture,
        recognizer: Recognizer,
        frame_skip: int = 3,
        obs_resize: tuple[int, int] = (160, 90),  # (w, h)
    ):
        super().__init__()
        self.moveset = moveset
        self.input = input_driver
        self.cap = capture
        self.rec = recognizer
        self.frame_skip = int(frame_skip)
        self.obs_resize = tuple(obs_resize)

        self._actions = self.moveset.list_actions()
        self.action_space = spaces.Discrete(len(self._actions))
        self.observation_space = spaces.Box(
            low=0, high=255,
            shape=(self.obs_resize[1], self.obs_resize[0], 3),
            dtype=np.uint8
        )

        self._last_time = None
        self._paused = False
        self._last_pause_toggle = 0.0
        self._step_i = 0

        self._sticky_dir = 0
        self._sticky_release_t = 0.0
        self._dir_down = 0

        self._last_attack_t = 0.0
        self._last_short_jump_t = 0.0
        self._last_long_jump_t = 0.0

        if _KB_OK:
            kb.add_hotkey(
                PAUSE_KEY,
                lambda: self._toggle_pause(),
                suppress=False,
                trigger_on_release=True,
            )

        self.rewarder = Rewarder(load_reward_cfg(self._load_rewards_cfg_safely()))

    def _load_rewards_cfg_safely(self) -> dict:
        try:
            from core.config import load_runtime_config
            root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
            cfg_path = os.path.join(root, "config", "runtime.json")
            if os.path.exists(cfg_path):
                cfg = load_runtime_config(cfg_path)
                return cfg.get("rewards", {}) or {}
        except Exception:
            pass
        return {}

    def _toggle_pause(self):
        now = time.time()
        if now - self._last_pause_toggle < PAUSE_DEBOUNCE_S:
            return
        self._last_pause_toggle = now
        self._paused = not self._paused
        if self._paused:
            self._release_move_keys()
            print(f"\n[PAUSE] ⏸️  (premi {PAUSE_KEY.upper()} per riprendere)")
        else:
            print(f"\n[PAUSE] ▶️  Ripresa")

    def _wait_if_paused(self):
        while self._paused:
            self._release_move_keys()
            time.sleep(0.1)

    def _hold_dir(self, dir_key: str):
        try:
            from pydirectinput import keyDown, keyUp
        except Exception:
            keyDown = keyUp = None

        now = time.time()
        left_key = self.input.keymap["LEFT"]
        right_key = self.input.keymap["RIGHT"]

        if dir_key == "LEFT":
            if self._dir_down == 1 and keyUp:
                keyUp(right_key)
            if self._dir_down != -1 and keyDown:
                keyDown(left_key)
            self._dir_down = -1
            self._sticky_dir = -1
        else:
            if self._dir_down == -1 and keyUp:
                keyUp(left_key)
            if self._dir_down != 1 and keyDown:
                keyDown(right_key)
            self._dir_down = 1
            self._sticky_dir = 1

        self._sticky_release_t = now + STICKY_HOLD_S

    def _update_sticky(self):
        now = time.time()
        if self._sticky_dir != 0 and now >= self._sticky_release_t:
            self._release_move_keys()
            self._sticky_dir = 0

    def _release_move_keys(self):
        try:
            from pydirectinput import keyUp
        except Exception:
            keyUp = None
        try:
            if keyUp and self._dir_down != 0:
                keyUp(self.input.keymap["LEFT"])
                keyUp(self.input.keymap["RIGHT"])
        finally:
            self._dir_down = 0

    # ========================== Gym API ==========================
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        frame = self.cap.grab()
        obs = self._preprocess(frame)

        self._last_time = time.time()
        self._step_i = 0
        self.rec.prev_hp = None
        self.rec.prev_pose = None
        self._paused = False
        self._sticky_dir = 0
        self._sticky_release_t = 0.0
        self._dir_down = 0
        self._last_attack_t = 0.0
        self._last_short_jump_t = 0.0
        self._last_long_jump_t = 0.0

        if hasattr(self, "rewarder"):
            self.rewarder.reset()

        print(f"[ENV] reset() | PAUSA={PAUSE_KEY.upper()}")
        return obs, {}

    def step(self, action_idx: int):
        self._wait_if_paused()
        self._update_sticky()
        self._step_i += 1

        action_id = self._actions[action_idx]
        spec = self.moveset.to_low_level(action_id)

        if action_id == ActionID.WALK_LEFT:
            self._hold_dir("LEFT")
        elif action_id == ActionID.WALK_RIGHT:
            self._hold_dir("RIGHT")
        else:
            self.input.press_combo(spec.keys, spec.hold_ms)

        # === ARMING WINDOW per l'hit-detection dopo ATTACK/JUMP_ATTACK ===
        now_tick = cv2.getTickCount() / cv2.getTickFrequency()
        now = time.time()
        if hasattr(self.rec, "arm_attack"):
            if action_id == ActionID.ATTACK:
                # finestra tipica per attacco a terra
                self.rec.arm_attack(now_tick, dur_ms=280)
            elif action_id == ActionID.JUMP_ATTACK:
                # un filo più lunga per animazione aerea
                self.rec.arm_attack(now_tick, dur_ms=320)

        # bookkeeping tempi ultima azione (come da tuo codice)
        if action_id == ActionID.ATTACK:
            self._last_attack_t = now
        if action_id == ActionID.SHORT_JUMP:
            self._last_short_jump_t = now
        if action_id == ActionID.LONG_JUMP:
            self._last_long_jump_t = now

        if spec.cooldown_ms:
            time.sleep(spec.cooldown_ms / 1000.0)

        frame = None
        for _ in range(self.frame_skip):
            self._wait_if_paused()
            frame = self.cap.grab()

        state = self.rec.step(frame)

        last_dxdy = getattr(self.rec, "_last_dxdy", (0.0, 0.0, 0.0, 0.0))
        now_ts = time.time()
        reward, rinfo = self.rewarder.compute(state, last_dxdy, action_id=action_id, now=now_ts, step_i=self._step_i)

        terminated = bool(state.dead)
        truncated = False

        obs = self._preprocess(frame)

        info = {
            "hp": state.hp,
            "dead": state.dead,
            "moved_right": state.moved_right,
            "moved_left": state.moved_left,
            "jumping": getattr(state, "jumping", False),
            "falling": getattr(state, "falling", False),
            "dealt": state.dealt_damage,
            "took": state.took_damage,
            "dxdy": last_dxdy,
            **rinfo,
        }
        return obs, float(reward), bool(terminated), bool(truncated), info

    def _preprocess(self, frame: np.ndarray) -> np.ndarray:
        import cv2
        out = cv2.resize(frame, self.obs_resize, interpolation=cv2.INTER_AREA)
        return out.astype(np.uint8)
