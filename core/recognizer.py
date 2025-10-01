# core/recognizer.py
# Riconoscitore per AI Silksong (fix movimento in pixel + HP robusto & cap a 5)
from __future__ import annotations
import cv2
import numpy as np
from dataclasses import dataclass
from collections import deque
from pathlib import Path
from typing import Optional, Tuple, List

def _resolve_under(base_dir: str, p: str | None) -> Optional[Path]:
    if not p:
        return None
    pp = Path(p)
    if not pp.is_absolute():
        pp = Path(base_dir) / pp
    return pp.resolve()

@dataclass
class GameState:
    dead: bool
    hp: int
    posed_x: float | None
    posed_y: float | None
    dealt_damage: bool
    took_damage: bool
    moved_left: bool
    moved_right: bool
    jumping: bool
    falling: bool
    enemy_in_hit_area: bool = False
    enemy_bbox: tuple[int, int, int, int] | None = None
    hit_roi_motion: float = 0.0
    # --- NEW ---
    hit_score: float = 0.0
    hit_weak: bool = False

class Recognizer:
    def __init__(
        self,
        roi_cfg: dict,
        templates_dir: str,

        # --- motion/smoothing (in PX) ---
        scroll_thr: float = 0.06,
        actor_dx_thr: float = 0.045,   # se <1.0 lo porto in px auto
        actor_alpha: float = 0.75,
        actor_deadband: float = 0.035, # se <1.0 lo porto in px auto

        # --- jump/fall flags (in PX) ---
        vert_dom_ratio: float = 1.5,
        dy_min: float = 0.16,          # se <1.0 -> px auto
        dy_jump_thr: float = 0.12,     # se <1.0 -> px auto
        dy_fall_thr: float = 0.18,     # se <1.0 -> px auto

        # --- HP smoothing/drop ---
        hp_match_thr: float = 0.74,
        hp_smooth_n: int = 7,
        hp_drop_confirm_n: int = 4,
        hp_cap: int = 5,               # tetto max cuori

        # --- hit flash (base) ---
        hit_alpha: float = 0.20,
        hit_thresh_abs: float = 38.0,      # compat: se non configuri le 2 soglie sotto, uso questa per "forte"
        hit_cooldown_s: float = 0.32,
        hit_topk_frac: float = 0.07,
        hit_topk_alpha: float = 0.30,
        hit_topk_delta: float = 16.0,

        # --- NEW: soglie doppie per MISS/HIT ---
        hit_weak_thr: float = 24.0,        # bagliore debole ⇒ MISS
        hit_strong_thr: float = None,      # se None ⇒ usa hit_thresh_abs

        # --- tracking box ---
        dyn_hit_area: bool = True,
        dyn_pad: int = 90,
        dyn_min_wh: tuple[int,int] = (200,160),
        dyn_max_wh: tuple[int,int] = (420,320),
        dyn_ema_alpha: float = 0.70,
        use_bias: bool = False,
        dyn_bias_y_pct: float = 0.0,
        dyn_offset_y: int = 0,
        dyn_bias_x_pct: float = 0.0,
        dyn_offset_x: int = 0,
        dyn_max_y_jump: int = 320,
        dyn_max_x_jump: int = 180,

        # --- template actor ---
        actor_tpl_path: str | None = "hornet.png",
        actor_mask_path: str | None = "hornet_mask.png",
        actor_scales: tuple[float,float,float] = (0.45, 1.80, 0.03),
        actor_match_thr: float = 0.52,

        # --- ROI quadrata per hit/death ---
        use_square_roi: bool = True,
        square_pad_px: int = 48,
        square_min_px: int = 220,
        square_max_px: int = 420,
        square_fixed_side_px: int = 320,

        # --- fallback colore actor ---
        use_color_fallback: bool = True,
        hsv_lower1: tuple[int,int,int] = (0, 60, 60),
        hsv_upper1: tuple[int,int,int] = (10, 255, 255),
        hsv_lower2: tuple[int,int,int] = (170, 60, 60),
        hsv_upper2: tuple[int,int,int] = (180, 255, 255),
        min_red_area_px: int = 90,
        color_top_cut_pct: float = 0.10,

        # --- ricerca ---
        lost_expand_px: int = 200,
        search_expand_y_px: int = 280,
        miss_to_expand: int = 10,
        lost_max_frames: int = 300,

        # --- HP (template+mask+colore) ---
        hp_tpl_path: str | None = "hp_heart.png",
        hp_mask_path: str | None = "hp_heart_mask.png",
        hp_scales: tuple[float,float,float] = (0.35, 0.90, 0.03),
        hp_peaks_thr: float = 0.72,
        hp_white_vmin: int = 205,
        hp_white_smax: int = 80,
        hp_cc_min_area: int = 45,
        hp_cc_max_area: int = 2200,
        hp_cc_min_ar: float = 0.6,
        hp_cc_max_ar: float = 1.6,
        hp_nms_dist_px: int = 14,
        hp_split_kernel: tuple[int,int] = (11, 3),
        hp_min_sep_px: int = 18,

        # --- anti-jitter & hysteresis ---
        motion_px_floor: float = 0.8,
        vert_px_floor: float = 0.9,
        move_confirm_n: int = 2,
        move_release_n: int = 3,
        jump_confirm_n: int = 3,
        fall_confirm_n: int = 3,
        color_motion_scale: float = 0.55,
        color_dx_thr_scale: float = 0.65,
        left_dx_thr_scale: float = 1.08,
        sign_consistency_n: int = 2,
        walk_window_n: int = 6,
        walk_disp_min: float = 2.4,
        walk_dir_ratio: float = 0.55,
        thr_enter_scale: float = 0.92,
        thr_exit_scale: float = 0.68,
        
        hit_debug_simple = True,
        disable_global_gate = True,
        disable_cc_gate = True,
        disable_white_gate = True, 

        **kwargs
    ):

        # --- FAST PATH / DECIMATION ---
        self._frame_i = 0
        self.fast_tpl_every = int(kwargs.get("tpl_every", 4))
        self.fast_global_every = int(kwargs.get("global_every", 20))
        self.fast_hp_tpl_every = int(kwargs.get("hp_tpl_every", 12))
        self.fast_need_tpl_after_miss = int(kwargs.get("need_tpl_after_miss", 3))
        self._miss_color_actor = 0
        
        self.roi = roi_cfg
        self.templates_dir = str(Path(templates_dir).resolve())

        def _pxize(v, base_px=12.0):
            return float(v * base_px) if float(v) < 1.0 else float(v)

        # ----- Motion/flags -----
        self.scroll_thr = float(scroll_thr)
        self.actor_dx_thr = _pxize(actor_dx_thr, 12.0)
        self.actor_alpha = float(actor_alpha)
        self.actor_deadband = _pxize(actor_deadband, 4.0)

        self.vert_dom_ratio = float(vert_dom_ratio)
        self.dy_min = _pxize(dy_min, 12.0)
        self.dy_jump_thr = _pxize(dy_jump_thr, 12.0)
        self.dy_fall_thr = _pxize(dy_fall_thr, 12.0)

        # HP smoothing/drop
        self.hp_match_thr = float(hp_match_thr)
        self.hp_drop_confirm_n = int(max(1, hp_drop_confirm_n))
        self.hp_cap = int(max(1, hp_cap))
        self._hp_hist = deque(maxlen=int(max(3, hp_smooth_n)))
        self._hp_prev_eval = None
        self._hp_drop_streak = 0

        # Hit flash (base)
        self.hit_alpha = float(hit_alpha)
        self.hit_thresh_abs = float(hit_thresh_abs)
        self.hit_cooldown_s = float(hit_cooldown_s)
        self.hit_topk_frac = float(hit_topk_frac)
        self.hit_topk_alpha = float(hit_topk_alpha)
        self.hit_topk_delta = float(hit_topk_delta)

        # NEW: soglie doppie
        self.hit_weak_thr = float(hit_weak_thr)
        self.hit_strong_thr = float(hit_strong_thr) if (hit_strong_thr is not None) else self.hit_thresh_abs

        # Tracking box
        self.dyn_hit_area = bool(dyn_hit_area)
        self.dyn_pad = int(dyn_pad)
        self.dyn_min_wh = tuple(dyn_min_wh)
        self.dyn_max_wh = tuple(dyn_max_wh)
        self.dyn_ema_alpha = float(dyn_ema_alpha)
        self.use_bias = bool(use_bias)
        self.dyn_bias_y_pct = float(dyn_bias_y_pct)
        self.dyn_offset_y = int(dyn_offset_y)
        self.dyn_bias_x_pct = float(dyn_bias_x_pct)
        self.dyn_offset_x = int(dyn_offset_x)
        self.dyn_max_y_jump = int(dyn_max_y_jump)
        self.dyn_max_x_jump = int(dyn_max_x_jump)

        # ROI quadrata
        self.use_square_roi = bool(use_square_roi)
        self.square_pad_px = int(square_pad_px)
        self.square_min_px = int(square_min_px)
        self.square_max_px = int(square_max_px)
        self.square_fixed_side_px = int(square_fixed_side_px)

        # Fallback colore actor
        self.use_color_fallback = bool(use_color_fallback)
        self.hsv_lower1 = np.array(hsv_lower1, dtype=np.uint8)
        self.hsv_upper1 = np.array(hsv_upper1, dtype=np.uint8)
        self.hsv_lower2 = np.array(hsv_lower2, dtype=np.uint8)
        self.hsv_upper2 = np.array(hsv_upper2, dtype=np.uint8)
        self.min_red_area_px = int(min_red_area_px)
        self.color_top_cut_pct = float(color_top_cut_pct)

        # Ricerca
        self.lost_expand_px = int(lost_expand_px)
        self.search_expand_y_px = int(search_expand_y_px)
        self.miss_to_expand = int(miss_to_expand)
        self.lost_max_frames = int(lost_max_frames)
        self._miss_streak = 0

        # Anti-jitter & hysteresis
        self.motion_px_floor = float(motion_px_floor)
        self.vert_px_floor   = float(vert_px_floor)
        self.move_confirm_n  = int(move_confirm_n)
        self.move_release_n  = int(move_release_n)
        self.jump_confirm_n  = int(jump_confirm_n)
        self.fall_confirm_n  = int(fall_confirm_n)
        self.walk_window_n   = int(walk_window_n)
        self.walk_disp_min   = float(walk_disp_min)
        self.walk_dir_ratio  = float(walk_dir_ratio)
        self.thr_enter_scale = float(thr_enter_scale)
        self.thr_exit_scale  = float(thr_exit_scale)
        self.sign_consistency_n = int(sign_consistency_n)
        self.color_motion_scale = float(color_motion_scale)
        self.color_dx_thr_scale = float(color_dx_thr_scale)
        self.left_dx_thr_scale  = float(left_dx_thr_scale)

        # Buffers
        self._prev_small = None
        self._prev_small_flow = None
        self._prev_center: Optional[Tuple[float,float]] = None
        self._ema_dx_actor = 0.0
        self._ema_dy_actor = 0.0
        self._last_dxdy = (0.0, 0.0, 0.0, 0.0)
        self._last_hit_t = 0.0
        self._dx_hist = deque(maxlen=max(3, self.walk_window_n))
        self._dx_sign_hist = deque(maxlen=max(4, self.sign_consistency_n))
        self._move_pos_streak = 0
        self._move_neg_streak = 0
        self._jump_streak = 0
        self._fall_streak = 0
        self._last_source = None  # "tpl" | "color"

        # ---- HP slot detection (cache) ----
        self._hp_slots = None
        self._hp_loc_frame = -999
        self.hp_locate_every = int(kwargs.get("hp_locate_every", 30))

        # soglie per classificare pieno/vuoto
        self.hp_fill_vmin = int(kwargs.get("hp_white_vmin", 210))
        self.hp_fill_smax = int(kwargs.get("hp_white_smax", 80))
        self.hp_fill_ratio_thr = float(kwargs.get("hp_fill_ratio_thr", 0.22))
        self.hp_tpl_thr_loc = float(kwargs.get("hp_tpl_thr_loc", 0.62))

        # area dinamica di valutazione (intorno all’attore)
        self.dyn_hit_area      = bool(kwargs.get("dyn_hit_area", True))
        self.dyn_pad           = int(kwargs.get("dyn_pad", 90))
        self.dyn_min_wh        = tuple(kwargs.get("dyn_min_wh", (200,160)))
        self.dyn_max_wh        = tuple(kwargs.get("dyn_max_wh", (420,320)))
        self.dyn_ema_alpha     = float(kwargs.get("dyn_ema_alpha", 0.7))
        self._hit_roi_ema      = None

        self._prev_gray        = None
        self._hit_ema          = 0.0
        self._last_hit_t       = 0.0
        
        self.hit_debug_simple = bool(hit_debug_simple)
        self.disable_global_gate = bool(disable_global_gate)
        self.disable_cc_gate  = bool(disable_cc_gate )
        self.disable_white_gate  = bool(disable_white_gate )

        # ------ HP template & mask ------
        hp_path = _resolve_under(self.templates_dir, kwargs.get("hp_tpl_path", "hp_heart.png"))
        mask_p  = _resolve_under(self.templates_dir, kwargs.get("hp_mask_path")) if kwargs.get("hp_mask_path") else None
        print(f"[INFO] HP tpl:  {hp_path}")
        print(f"[INFO] HP mask: {mask_p}")

        self.hp_tpl_img  = None
        self.hp_tpl_gray = None
        self.hp_tpl_mask = None
        self.hp_tpl      = None
        self.hp_mask     = None

        raw = cv2.imread(str(hp_path), cv2.IMREAD_UNCHANGED) if (hp_path and Path(hp_path).exists()) else None
        if raw is None:
            print(f"[WARN] HP template missing: {hp_path} (HP becomes optional)")
        else:
            self.hp_tpl_img = raw.copy()
            if raw.ndim == 3 and raw.shape[2] == 4:
                bgr = raw[:, :, :3]
                alpha = raw[:, :, 3]
                self.hp_tpl_gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
                self.hp_tpl_mask = (alpha > 10).astype(np.uint8) * 255
            else:
                bgr = raw if raw.ndim == 3 else cv2.cvtColor(raw, cv2.COLOR_GRAY2BGR)
                self.hp_tpl_gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
                m = (self.hp_tpl_gray > 10).astype(np.uint8) * 255
                m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3,3), np.uint8), iterations=1)
                self.hp_tpl_mask = m
            if mask_p and Path(mask_p).exists():
                m = cv2.imread(str(mask_p), cv2.IMREAD_GRAYSCALE)
                if m is not None:
                    m = cv2.resize(m, (self.hp_tpl_gray.shape[1], self.hp_tpl_gray.shape[0]), interpolation=cv2.INTER_NEAREST)
                    self.hp_tpl_mask = m
            self.hp_tpl  = self.hp_tpl_gray
            self.hp_mask = self.hp_tpl_mask

        # HP params
        self.hp_scales = kwargs.get("hp_scales", (0.35, 0.90, 0.03))
        self.hp_peaks_thr = float(kwargs.get("hp_peaks_thr", 0.72))
        self.hp_white_vmin = int(kwargs.get("hp_white_vmin", 205))
        self.hp_white_smax = int(kwargs.get("hp_white_smax", 80))
        self.hp_cc_min_area = int(kwargs.get("hp_cc_min_area", 45))
        self.hp_cc_max_area = int(kwargs.get("hp_cc_max_area", 2200))
        self.hp_cc_min_ar = float(kwargs.get("hp_cc_min_ar", 0.6))
        self.hp_cc_max_ar = float(kwargs.get("hp_cc_max_ar", 1.6))
        self.hp_nms_dist_px = int(kwargs.get("hp_nms_dist_px", 14))
        self.hp_split_kernel = tuple(kwargs.get("hp_split_kernel", (11,3)))
        self.hp_min_sep_px = int(kwargs.get("hp_min_sep_px", 18))

        # ------ Actor template/mask ------
        actor_p = _resolve_under(self.templates_dir, kwargs.get("actor_tpl_path", actor_tpl_path)) if actor_tpl_path else None
        actor_m = _resolve_under(self.templates_dir, kwargs.get("actor_mask_path", actor_mask_path)) if actor_mask_path else None
        print(f"[INFO] Actor tpl:  {actor_p}")
        print(f"[INFO] Actor mask: {actor_m}")
        self.actor_tpl  = cv2.imread(str(actor_p), cv2.IMREAD_UNCHANGED) if (actor_p and Path(actor_p).exists()) else None
        self.actor_mask = cv2.imread(str(actor_m), cv2.IMREAD_GRAYSCALE) if (actor_m and Path(actor_m).exists()) else None
        if self.actor_tpl is None:  print(f"[WARN] Could not load actor_tpl:  {actor_p}")
        if self.actor_mask is None: print(f"[WARN] Could not load actor_mask: {actor_m}")
        self.actor_scales = actor_scales
        self.actor_match_thr = float(actor_match_thr)

        self._actor_box: Optional[Tuple[int,int,int,int]] = None
        self._boot_box = tuple(self.roi.get("hit_area", (810, 450, 220, 220)))

        # --- Precompute actor pyramid ---
        self._actor_levels = []
        if self.actor_tpl is not None:
            tpl = self.actor_tpl
            if tpl.ndim == 3 and tpl.shape[2] == 4:
                base_gray = cv2.cvtColor(tpl[:, :, :3], cv2.COLOR_BGR2GRAY)
                base_mask = tpl[:, :, 3]
            else:
                base_gray = cv2.cvtColor(tpl, cv2.COLOR_BGR2GRAY) if tpl.ndim == 3 else tpl.copy()
                base_mask = self.actor_mask

            s0, s1, ds = self.actor_scales
            s = s0
            while s <= s1 + 1e-9:
                te = cv2.resize(base_gray, (0,0), fx=s, fy=s, interpolation=cv2.INTER_AREA)
                m  = cv2.resize(base_mask, (te.shape[1], te.shape[0]), interpolation=cv2.INTER_NEAREST) if base_mask is not None else None
                if min(te.shape[:2]) >= 12:
                    self._actor_levels.append({"s": float(s), "gray": te, "mask": m, "wh": (te.shape[1], te.shape[0])})
                s += ds

    def _clamp_box(self, x, y, w, h, W, H):
        x = max(0, min(int(x), W - 1))
        y = max(0, min(int(y), H - 1))
        w = max(1, min(int(w), W - x))
        h = max(1, min(int(h), H - y))
        return x, y, w, h

    def _square_from_box(self, bx, by, bw, bh, W, H):
        cx = bx + bw // 2; cy = by + bh // 2
        side = self.square_fixed_side_px if self.square_fixed_side_px > 0 else max(bw, bh) + 2 * self.square_pad_px
        side = max(self.square_min_px, min(self.square_max_px, side))
        sqx = cx - side // 2; sqy = cy - side // 2
        sqx, sqy, side, side = self._clamp_box(sqx, sqy, side, side, W, H)
        return [sqx, sqy, side, side]

    # ---------- utils ----------
    def _nms1d(self, xs: List[float], scores: List[float], dist: int) -> List[int]:
        if not xs: return []
        xs = np.asarray(xs, dtype=np.float32)
        scr = np.asarray(scores, dtype=np.float32)
        idx = np.argsort(scr)[::-1]
        keep = []
        taken = np.zeros(xs.shape[0], dtype=bool)
        for i in idx:
            if taken[i]: continue
            keep.append(int(i))
            taken |= (np.abs(xs - xs[i]) <= dist)
        return keep

    # ---------- HP ----------
    def _hp_via_template(self, hud_gray):
        if self.hp_tpl_gray is None or self.hp_tpl_mask is None:
            return None
        H, W = hud_gray.shape[:2]
        s0, s1, ds = self.hp_scales
        peaks = []
        s = s0
        while s <= s1 + 1e-9:
            te = cv2.resize(self.hp_tpl_gray, (0,0), fx=s, fy=s, interpolation=cv2.INTER_AREA)
            m  = cv2.resize(self.hp_tpl_mask, (te.shape[1], te.shape[0]), interpolation=cv2.INTER_NEAREST)
            th, tw = te.shape[:2]
            if th >= H or tw >= W or min(th, tw) < 6:
                s += ds; continue
            res = cv2.matchTemplate(hud_gray, te, cv2.TM_CCORR_NORMED, mask=m)
            loc = np.where(res >= max(self.hp_peaks_thr, 0.60))
            for y, x in zip(*loc):
                peaks.append((x + tw/2.0, y + th/2.0, float(res[y, x])))
            s += ds
        if not peaks: return None

        # Prendo solo i 5 migliori più a sinistra (layout tipico orizzontale)
        peaks.sort(key=lambda p: (p[0], -p[2]))  # per x crescente, score decrescente
        xs = [p[0] for p in peaks]
        sc = [p[2] for p in peaks]
        keep = self._nms1d(xs, sc, self.hp_nms_dist_px)
        keep = sorted(keep, key=lambda i: xs[i])[:self.hp_cap]
        return len(keep)

    def _hp_via_color(self, crop_bgr):
        """
        Conta i cuori pieni nella ROI HP usando solo colore.
        Restituisce un intero >=0, oppure None se non affidabile.
        """
        import cv2, numpy as np

        H, W = crop_bgr.shape[:2]
        if H < 10 or W < 50:
            return None

        hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)

        # BIANCO "vero": molto chiaro, poco saturo
        vmin = int(getattr(self, "hp_white_vmin", 220))   # era 205
        smax = int(getattr(self, "hp_white_smax", 70))    # era 80
        mask_white = cv2.inRange(hsv,
                                (0, 0, vmin),
                                (180, smax, 255))

        # piccolo clean
        mask_white = cv2.medianBlur(mask_white, 3)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3,3))
        mask_white = cv2.morphologyEx(mask_white, cv2.MORPH_OPEN, kernel, iterations=1)

        # connessi
        num, labels, stats, centroids = cv2.connectedComponentsWithStats(mask_white, connectivity=8)

        if num <= 1:
            return 0

        # filtri geometrici + luminanza interna (scarta slot vuoti scuri)
        min_area = int(getattr(self, "hp_cc_min_area", 120))   # ↑ (prima 45)
        max_area = int(getattr(self, "hp_cc_max_area", 1200))  # un po' più stretto
        min_ar   = float(getattr(self, "hp_cc_min_ar", 0.6))
        max_ar   = float(getattr(self, "hp_cc_max_ar", 1.6))
        v_mean_thr = int(getattr(self, "hp_v_mean_thr", 210))  # NEW: media V minima

        V = hsv[...,2]

        xs = []
        for i in range(1, num):
            x, y, w, h, area = stats[i, 0], stats[i, 1], stats[i, 2], stats[i, 3], stats[i, 4]
            if area < min_area or area > max_area:
                continue
            ar = w / max(1, h)
            if not (min_ar <= ar <= max_ar):
                continue

            # media V sul blob
            roi = V[y:y+h, x:x+w]
            lbl = (labels[y:y+h, x:x+w] == i)
            if roi.size == 0:
                continue
            v_mean = float(roi[lbl].mean()) if lbl.any() else 0.0
            if v_mean < v_mean_thr:
                continue  # scarta foglia scura

            xs.append((x, y, w, h, area))

        if not xs:
            return 0

        # tieni solo picchi separati in X (NMS 1D)
        xs.sort(key=lambda t: t[0])
        picked = []
        last_x = -1e9
        sep = int(getattr(self, "hp_nms_dist_px", 14))
        for t in xs:
            if (t[0] - last_x) >= sep:
                picked.append(t)
                last_x = t[0]

        # massimo 5
        return min(5, len(picked))

    def _hp_locate_slots(self, crop_bgr):
        import cv2, numpy as np

        gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
        tpl = self.hp_tpl_gray
        msk = self.hp_tpl_mask
        if tpl is None or msk is None:
            return None

        th, tw = tpl.shape[:2]
        H, W = gray.shape[:2]
        if H <= th or W <= tw:
            return None

        res = cv2.matchTemplate(gray, tpl, cv2.TM_CCOEFF_NORMED, mask=msk)
        thr = float(getattr(self, "hp_tpl_thr_loc", 0.60))  # leggermente più permissivo

        ys, xs = np.where(res >= thr)
        if xs.size == 0:
            # fallback: prendi i top-k massimi distanziati
            k = 10
            peaks = []
            tmp = res.copy()
            for _ in range(k):
                _, mx, _, loc = cv2.minMaxLoc(tmp)
                if mx < thr * 0.85:
                    break
                x, y = loc
                peaks.append((x, y, float(mx)))
                cv2.rectangle(tmp, (x-8, y-8), (x+8, y+8), 0, -1)
            if not peaks:
                return None
            xs = np.array([p[0] for p in peaks]); ys = np.array([p[1] for p in peaks])

        # NMS 1D su X
        pts = sorted([(int(x), int(y)) for x, y in zip(xs, ys)], key=lambda p: p[0])
        picked = []
        lastx = -10**9
        min_sep = int(getattr(self, "hp_nms_dist_px", 14))
        for x, y in pts:
            if x - lastx >= min_sep:
                picked.append((x, y))
                lastx = x

        if len(picked) < 3:
            return None

        # box slot (leggermente più larghi)
        slots = []
        pad = 2
        for x, y in picked[:5]:
            bx, by, bw, bh = x - pad, y - pad, tw + 2*pad, th + 2*pad
            slots.append([bx, by, bw, bh])
        slots.sort(key=lambda b: b[0])

        # se <5, estrapola spaziatura
        if len(slots) >= 3 and len(slots) < 5:
            dxs = [slots[i+1][0] - slots[i][0] for i in range(len(slots)-1)]
            step = int(np.median(dxs))
            while len(slots) < 5:
                last = slots[-1]
                slots.append([last[0]+step, last[1], last[2], last[3]])

        return slots[:5]

    def _hp_count_from_slots(self, crop_bgr, slots):
        import cv2, numpy as np
        hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
        H, W = hsv.shape[:2]

        vmin = int(getattr(self, "hp_fill_vmin", 200))  # prima 210
        smax = int(getattr(self, "hp_fill_smax", 80))
        white = cv2.inRange(hsv, (0, 0, vmin), (180, smax, 255))
        white = cv2.medianBlur(white, 3)

        filled = []
        for bx, by, bw, bh in slots:
            bx = max(0, min(W-1, bx)); by = max(0, min(H-1, by))
            bw = max(1, min(W-bx, bw)); bh = max(1, min(H-by, bh))
            # ritaglio più centrale (evita bordi scuri/segmenti)
            ix = bx + int(bw*0.22); iw = max(1, int(bw*0.56))
            iy = by + int(bh*0.22); ih = max(1, int(bh*0.56))
            m = white[iy:iy+ih, ix:ix+iw]
            if m.size == 0:
                filled.append(False); continue
            ratio = float((m > 0).sum()) / float(m.size)
            filled.append(ratio >= float(getattr(self, "hp_fill_ratio_thr", 0.18)))

        # contiguità da sinistra
        count = 0
        for f in filled:
            if f: count += 1
            else: break
        return int(max(0, min(5, count)))

    def estimate_hp_raw(self, frame_bgr):
        import cv2

        # ROI presente?
        if "hp_hud" not in self.roi:
            return None
        x, y, w, h = map(int, self.roi["hp_hud"])
        if w <= 0 or h <= 0:
            return None

        crop = frame_bgr[y:y+h, x:x+w]
        if crop.size == 0:
            return None

        # (0) init per confronto storico
        if not hasattr(self, "_hp_prev_eval"):
            self._hp_prev_eval = None

        # (1) rilocalizza sedi ogni N frame o se assenti/forzate
        need_locate = (self._hp_slots is None) or \
                    (self._frame_i - self._hp_loc_frame >= int(getattr(self, "hp_locate_every", 30)))
        if need_locate:
            slots = self._hp_locate_slots(crop)
            if slots is not None and len(slots) >= 3:
                self._hp_slots = slots[:5]
                self._hp_loc_frame = self._frame_i

        # (2) se ho le sedi, classifico per pieno/vuoto
        if self._hp_slots:
            n = int(max(0, min(5, self._hp_count_from_slots(crop, self._hp_slots))))

            # Heuristica: se la lettura cambia in modo “assurdo”
            # (es. da >=3 a <=1 o viceversa), forza una rilocalizzazione al prossimo frame
            prev = self._hp_prev_eval if self._hp_prev_eval is not None else n
            if (n <= 1 and prev >= 3) or (n >= 4 and prev <= 1):
                # trigger re-locate next step
                self._hp_loc_frame = -999

            self._hp_prev_eval = n
            return n

        # (3) fallback “legacy” (colore/template) se non ho slot
        n_col = self._hp_via_color(crop)
        n_tpl = None
        fast_every = int(getattr(self, "fast_hp_tpl_every", 12))
        if (self._frame_i % fast_every == 0) or (n_col is None):
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            n_tpl = self._hp_via_template(gray)

        if isinstance(n_col, int) and n_col >= 0:
            n = n_col
        elif isinstance(n_tpl, int) and n_tpl >= 0:
            n = n_tpl
        else:
            n = -1

        n = int(max(0, min(5, n)))
        self._hp_prev_eval = n
        return n

    def _hp_stabilize(self, hp_raw: int | None) -> int:
        if hp_raw is None or hp_raw < 0:
            return -1
        hp_raw = int(max(0, min(self.hp_cap, hp_raw)))
        self._hp_hist.append(hp_raw)
        return int(np.median(self._hp_hist)) if self._hp_hist else hp_raw

    # ---------- hit flash ----------
    def _detect_hit_flash(self, frame_bgr, now_s: float) -> bool:
        """
        Rileva lampo di hit con anti-FP:
        - blocco in aria (salto/caduta)
        - blocco mentre si cammina forte (walk-gate)
        - (opzionale) finestra armata post-ATTACK
        - forma 'slash' (rettangolo minimo allungato + bassa circolarità)
        - score (top-k + EMA)
        - True solo su transizione a strong confermata (no doppi conteggi)
        """
        import cv2, numpy as np
        pi = np.pi

        # --- Soglie base ---
        weak_thr    = float(getattr(self, "hit_weak_thr", 35.0))
        strong_thr  = float(getattr(self, "hit_strong_thr", 100.0))
        weak_hys    = weak_thr   * float(getattr(self, "weak_hys_scale",   0.80))
        strong_hys  = strong_thr * float(getattr(self, "strong_hys_scale", 0.98))
        cooldown_s  = float(getattr(self, "hit_cooldown_s", 0.22))

        # score (top-k + EMA)
        topk_frac   = float(getattr(self, "hit_topk_frac", 0.02))
        topk_alpha  = float(getattr(self, "hit_topk_alpha", 0.65))
        ema_alpha   = float(getattr(self, "hit_alpha",      0.10))

        # anti-rumore statistico / cluster
        per_pix_min    = float(getattr(self, "hit_pix_min", 4.0))
        std_alpha      = float(getattr(self, "hit_std_alpha", 1.6))
        min_cc_area    = int(getattr(self,  "hit_min_cc_area", 140))
        max_cc_frac    = float(getattr(self, "hit_max_cc_frac", 0.20))
        min_topk_cover = float(getattr(self, "hit_min_topk_cover", 0.006))
        min_dmean      = float(getattr(self, "hit_min_dmean", 0.9))

        # GATE forma "slash"
        min_ar   = float(getattr(self, "hit_min_ar", 1.8))     # più alto → più allungato
        max_circ = float(getattr(self, "hit_max_circ", 0.55))  # più basso → meno rotondo

        # GATE globale: ROI >> resto frame
        roi_full_ratio_min = float(getattr(self, "hit_roi_full_ratio_min", 1.6))

        # GATE: blocco in aria
        block_air   = bool(getattr(self, "hit_block_air", True))
        air_dy_thr  = float(getattr(self, "hit_air_dy_thr", 18.0))

        # GATE: blocco camminata forte
        gate_walk   = bool(getattr(self, "hit_block_walk", True))
        walk_dx_thr = float(getattr(self, "hit_walk_dx_thr", 10.0))  # px/frame

        # Finestra armata post-ATTACK (opzionale)
        gate_attack = bool(getattr(self, "hit_gate_attack", False))
        armed_from  = float(getattr(self, "_attack_armed_from", 0.0))
        armed_until = float(getattr(self, "_attack_armed_until", 0.0))
        armed_now   = (now_s >= armed_from) and (now_s <= armed_until) if gate_attack else True

        # Debug della finestra armata (opzionale)
        if getattr(self, "hit_debug_arm", False):
            dx_dbg = 0.0
            if hasattr(self, "_last_dxdy"):
                try:
                    _, _, dx_dbg, _ = self._last_dxdy
                except Exception:
                    pass
            print(f"[HIT][ARM] armed={armed_now} win=({armed_from:.3f},{armed_until:.3f}) now={now_s:.3f} dx={dx_dbg:.2f}")

        strong_confirm_n = int(getattr(self, "hit_strong_confirm_n", 2))
        if not hasattr(self, "_strong_streak"): self._strong_streak = 0
        if not hasattr(self, "_hit_state"):     self._hit_state = "idle"
        if not hasattr(self, "_last_hit_t"):    self._last_hit_t = 0.0
        if not hasattr(self, "_hit_ema"):       self._hit_ema = 0.0

        # --- ROI ---
        if "hit_area" not in self.roi:
            self._last_hit_score = 0.0; self._last_hit_weak = False
            return False
        x, y, w, h = map(int, self.roi["hit_area"])
        H, W = frame_bgr.shape[:2]
        if w <= 0 or h <= 0:
            self._last_hit_score = 0.0; self._last_hit_weak = False
            return False
        x = max(0, min(x, W-1)); y = max(0, min(y, H-1))
        w = max(1, min(w, W - x)); h = max(1, min(h, H - y))

        # --- Gate: blocco in aria ---
        if block_air and hasattr(self, "_last_dxdy"):
            try:
                _, _, _, dy_ac = self._last_dxdy
                if abs(dy_ac) >= air_dy_thr:
                    self._last_hit_score = 0.0; self._last_hit_weak = False
                    return False
            except Exception:
                pass

        # --- Gate: finestra armata ---
        if not armed_now:
            self._last_hit_score = 0.0; self._last_hit_weak = False
            return False

        # --- Gate: camminata forte ---
        if gate_walk and hasattr(self, "_last_dxdy"):
            try:
                _, _, dx_ac, _ = self._last_dxdy
                if abs(dx_ac) >= walk_dx_thr:
                    self._last_hit_score = 0.0; self._last_hit_weak = False
                    self._strong_streak = 0
                    return False
            except Exception:
                pass

        # --- HSV V + buffer precedente ---
        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
        V_full = hsv[:, :, 2].astype(np.float32)

        if not hasattr(self, "_prev_full_V") or self._prev_full_V is None or self._prev_full_V.shape != V_full.shape:
            self._prev_full_V = V_full.copy()
            self._last_hit_score = 0.0
            self._last_hit_weak = False
            self._strong_streak = 0
            return False

        prev_full = self._prev_full_V
        diff_full = V_full - prev_full
        np.maximum(diff_full, 0, out=diff_full)  # solo alzate di luce

        prev_roi = prev_full[y:y+h, x:x+w]
        curr_roi = V_full[y:y+h, x:x+w]
        diff = curr_roi - prev_roi
        np.maximum(diff, 0, out=diff)

        # aggiorna buffer per il prossimo frame
        self._prev_full_V = V_full.copy()

        # --- Gate globale: ROI deve spiccare ---
        roi_dmean = float(diff.mean())
        if roi_dmean < min_dmean:
            self._last_hit_score = 0.0; self._last_hit_weak = False
            return False

        mask_frame = np.ones_like(diff_full, dtype=bool)
        mask_frame[y:y+h, x:x+w] = False
        bg = diff_full[mask_frame]
        bg_mean = float(bg.mean()) if bg.size else 1e-6
        ratio = roi_dmean / max(bg_mean, 1e-6)
        if ratio < roi_full_ratio_min:
            self._last_hit_score = 0.0; self._last_hit_weak = False
            return False

        # --- Soglia adattiva e cluster ---
        dstd  = float(diff.std())
        p95   = float(np.percentile(diff, 95))
        tau   = max(p95, roi_dmean + std_alpha * dstd, per_pix_min)
        mask = (diff >= tau).astype(np.uint8)

        num, lab, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        best_area, best_label = 0, -1
        for lbl in range(1, num):
            area = int(stats[lbl, cv2.CC_STAT_AREA])
            if area > best_area:
                best_area, best_label = area, lbl
        roi_area = w * h
        if best_label == -1 or best_area < min_cc_area or best_area > max_cc_frac * roi_area:
            self._last_hit_score = 0.0; self._last_hit_weak = False
            return False

        m = (lab == best_label).astype(np.uint8)
        contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            c = max(contours, key=cv2.contourArea)
            area_c = float(cv2.contourArea(c))
            per_c  = float(cv2.arcLength(c, True)) + 1e-6
            circ   = 4.0 * pi * area_c / (per_c * per_c)

            rect = cv2.minAreaRect(c)
            rw, rh = rect[1][0], rect[1][1]
            ar = (max(rw, rh) / max(1.0, min(rw, rh))) if (rw > 0 and rh > 0) else 0.0

            # GATE forma "slash"
            if (ar < min_ar) or (circ > max_circ):
                self._last_hit_score = 0.0; self._last_hit_weak = False
                return False

        # --- Score (top-k + EMA) ---
        flat = diff.reshape(-1)
        if flat.size < 32:
            self._last_hit_score = 0.0; self._last_hit_weak = False
            return False
        k = max(32, int(topk_frac * flat.size))
        if k >= flat.size: k = flat.size - 1
        thr_k = np.partition(flat, -k)[-k]
        topk = flat[flat >= thr_k]
        topk_cover = topk.size / float(flat.size)
        topk_mean  = float(topk.mean()) if topk.size > 0 else 0.0

        self._hit_ema = (1.0 - ema_alpha) * self._hit_ema + ema_alpha * roi_dmean
        score = topk_alpha * topk_mean + (1.0 - topk_alpha) * self._hit_ema
        if topk_cover < min_topk_cover:
            score = 0.0

        self._last_hit_score = float(score)

        # --- Classifica frame corrente ---
        is_strong = (score >= strong_thr)
        is_weak   = (weak_thr <= score < strong_thr)

        # Conferma strong su N frame
        if is_strong:
            self._strong_streak += 1
        else:
            self._strong_streak = 0
        is_strong_confirmed = is_strong and (self._strong_streak >= strong_confirm_n)

        # FSM + cooldown
        state = self._hit_state
        prev_state = state
        in_cd = (now_s - float(self._last_hit_t)) < cooldown_s

        if state == "idle":
            if is_strong_confirmed and not in_cd: state = "strong"
            elif is_weak:                          state = "weak"
        elif state == "weak":
            if is_strong_confirmed and not in_cd: state = "strong"
            elif score < weak_hys:                state = "idle"
        elif state == "strong":
            if score < strong_hys:                state = "weak" if is_weak else "idle"

        self._hit_state = state
        self._last_hit_weak = (state == "weak")

        # --- Log continuo ---
        if is_strong:
            print(f"[HIT] STRONG score={score:.1f} thr={strong_thr} ROI[{x},{y},{w},{h}]")
        elif is_weak:
            print(f"[HIT] weak   score={score:.1f} thr={weak_thr} ROI[{x},{y},{w},{h}]")

        # Evento su ENTRATA in strong confermata e fuori cooldown
        if (state == "strong") and (prev_state != "strong") and is_strong_confirmed and not in_cd:
            self._last_hit_t = now_s
            # auto-disarm: chiudi la finestra armata per evitare scie post-colpo
            if hasattr(self, "_attack_armed_until"):
                self._attack_armed_until = now_s - 1e-3
            return True

        return False

    def arm_attack(self, now_s: float, dur_ms: int = 280, pre_ms: int = 0):
        """Arma l’accettazione degli hit per ~dur_ms ms dopo ATTACK."""
        self._attack_armed_from  = now_s + pre_ms / 1000.0
        self._attack_armed_until = now_s + dur_ms / 1000.0

    # ---------- actor detection ----------
    def _detect_actor_via_template(self, frame_bgr, search_rect=None):
        if not self._actor_levels:
            return None
        H, W = frame_bgr.shape[:2]
        if search_rect is not None:
            sx, sy, sw, sh = self._clamp_box(*search_rect, W, H)
            crop = frame_bgr[sy:sy+sh, sx:sx+sw]; off = (sx, sy)
        else:
            crop = frame_bgr; off = (0, 0)

        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        best, best_v = None, -1.0

        for L in self._actor_levels:
            te, m = L["gray"], L["mask"]
            th, tw = te.shape[:2]
            if th >= gray.shape[0] or tw >= gray.shape[1]:
                continue
            res = cv2.matchTemplate(gray, te, cv2.TM_CCOEFF_NORMED, mask=m)
            minV, maxV, minL, maxL = cv2.minMaxLoc(res)
            if maxV > best_v:
                x, y = maxL
                bw_raw, bh_raw = tw, th
                bw = max(self.dyn_min_wh[0], min(self.dyn_max_wh[0], bw_raw + 2 * self.dyn_pad))
                bh = max(self.dyn_min_wh[1], min(self.dyn_max_wh[1], bh_raw + 2 * self.dyn_pad))
                bx = off[0] + x + (bw_raw // 2) - bw // 2
                by = off[1] + y + (bh_raw // 2) - bh // 2
                bx, by, bw, bh = self._clamp_box(bx, by, bw, bh, W, H)
                best, best_v = (bx, by, bw, bh, float(maxV)), float(maxV)

        return best if (best and best[4] >= self.actor_match_thr) else None

    def _dyn_hit_roi(self, frame_bgr, actor_bbox):
        # actor_bbox: (x,y,w,h) in coordinate frame
        import numpy as np
        H, W = frame_bgr.shape[:2]
        if not actor_bbox:
            # fallback: usa hit_area fisso da config
            ax, ay, aw, ah = map(int, getattr(self, "hit_area", (810,450,220,220)))
            ax = max(0, min(W-1, ax)); ay = max(0, min(H-1, ay))
            aw = max(1, min(W-ax, aw)); ah = max(1, min(H-ay, ah))
            return (ax, ay, aw, ah)

        x, y, w, h = map(int, actor_bbox)
        pad = int(self.dyn_pad)
        rx, ry = x - pad, y - pad
        rw, rh = w + 2*pad, h + 2*pad

        # clamp + limiti min/max
        mnw, mnh = self.dyn_min_wh
        mxw, mxh = self.dyn_max_wh
        rw = int(np.clip(rw, mnw, mxw))
        rh = int(np.clip(rh, mnh, mxh))
        rx = int(np.clip(x + w//2 - rw//2, 0, max(0, W-rw)))
        ry = int(np.clip(y + h//2 - rh//2, 0, max(0, H-rh)))

        roi = (rx, ry, rw, rh)
        # EMA per stabilizzare
        if self._hit_roi_ema is None:
            self._hit_roi_ema = roi
        else:
            ax = self.dyn_ema_alpha
            ex, ey, ew, eh = self._hit_roi_ema
            rx = int(ax*ex + (1-ax)*rx); ry = int(ax*ey + (1-ax)*ry)
            rw = int(ax*ew + (1-ax)*rw); rh = int(ax*eh + (1-ax)*rh)
            self._hit_roi_ema = (rx, ry, rw, rh)
        return self._hit_roi_ema

    def _update_hit_signal(self, frame_bgr, now, actor_bbox=None):
        """
        Rileva il 'flash' di un colpo a segno nella ROI attorno all'attore.
        Ritorna True una sola volta per colpo (rispetta il cooldown).
        """
        import cv2, numpy as np, time

        H, W = frame_bgr.shape[:2]
        if H == 0 or W == 0:
            return False

        # ROI: dinamica intorno all'attore oppure fissa
        rx, ry, rw, rh = self._dyn_hit_roi(frame_bgr, actor_bbox) if self.dyn_hit_area \
                         else tuple(getattr(self, "hit_area", (810,450,220,220)))
        roi = frame_bgr[ry:ry+rh, rx:rx+rw]
        if roi.size == 0:
            return False

        # differenza luminanza con il frame precedente
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

        if self._prev_gray is None or self._prev_gray.shape != gray.shape:
            self._prev_gray = gray.copy()
            return False

        diff = cv2.subtract(gray, self._prev_gray)  # solo aumenti di luce
        self._prev_gray = gray.copy()

        # top-k: prendiamo la frazione più luminosa
        flat = diff.reshape(-1).astype(np.float32)
        if flat.size < 32:
            return False
        k = max(8, int(self.hit_topk_frac * flat.size))
        if k >= flat.size:
            k = flat.size - 1
        thresh = np.partition(flat, -k)[-k]
        top = flat[flat >= thresh]
        top_mean = float(top.mean()) if top.size > 0 else 0.0

        # combina EMA e top-k
        self._hit_ema = self.hit_alpha * self._hit_ema + (1.0 - self.hit_alpha) * float(diff.mean())
        score = self.hit_topk_alpha * top_mean + (1.0 - self.hit_topk_alpha) * self._hit_ema
        score += self.hit_topk_delta

        # cooldown
        if (now - self._last_hit_t) < self.hit_cooldown_s:
            return False

        if score >= self.hit_thresh_abs:
            self._last_hit_t = now
            return True
        return False

    def _detect_actor_via_color(self, frame_bgr, search_rect=None):
        if not self.use_color_fallback:
            return None
        H, W = frame_bgr.shape[:2]
        if search_rect is not None:
            sx, sy, sw, sh = self._clamp_box(*search_rect, W, H)
            img = frame_bgr[sy:sy+sh, sx:sx+sw]; offx, offy = sx, sy
        else:
            img = frame_bgr; offx, offy = 0, 0

        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        m1 = cv2.inRange(hsv, self.hsv_lower1, self.hsv_upper1)
        m2 = cv2.inRange(hsv, self.hsv_lower2, self.hsv_upper2)
        mask = cv2.bitwise_or(m1, m2)
        mask = cv2.medianBlur(mask, 5)
        kernel = np.ones((3,3), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)

        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts: return None
        cnts = sorted(cnts, key=cv2.contourArea, reverse=True)
        top_cut = int(img.shape[0] * self.color_top_cut_pct)
        for c in cnts:
            area = cv2.contourArea(c)
            if area < self.min_red_area_px: continue
            x, y, w, h = cv2.boundingRect(c)
            if (y + h//2) < top_cut: continue
            bx = offx + x - self.dyn_pad//3
            by = offy + y - self.dyn_pad//3
            bw = w + 2*self.dyn_pad//3
            bh = h + 2*self.dyn_pad//3
            return self._clamp_box(bx, by, bw, bh, W, H)
        return None

    # ---------- dx/dy con compensazione scroll ----------
    def _dxdy_flow(self, frame_bgr):
        self._frame_i += 1

        # --- global (camera) flow su immagine ridotta ---
        gray_full = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        small = cv2.resize(gray_full, (128, 72), interpolation=cv2.INTER_AREA)
        if self._prev_small_flow is None:
            self._prev_small_flow = small.copy()
            global_dx = global_dy = 0.0
        else:
            flow = cv2.calcOpticalFlowFarneback(self._prev_small_flow, small, None, 0.5, 3, 15, 3, 5, 1.2, 0)
            self._prev_small_flow = small.copy()
            fx = flow[...,0].reshape(-1); fy = flow[...,1].reshape(-1)
            global_dx = float(np.median(fx)); global_dy = float(np.median(fy))

        H, W = gray_full.shape[:2]
        gdx_px = global_dx * (W / 128.0)
        gdy_px = global_dy * (H / 72.0)

        # --- search rect progressiva ---
        search_rect = None
        if self._actor_box is not None:
            ax, ay, aw, ah = self._actor_box
            ex_small = max(40, self.dyn_pad)          # piccola area: veloce
            ey_small = max(60, self.search_expand_y_px//2)
            search_rect = (ax - ex_small, ay - ey_small, aw + 2*ex_small, ah + 2*ey_small)

        cand = None; src = None

        # 1) COLOR-FIRST: sempre provato (economico). Se non trova, conta "miss".
        col = self._detect_actor_via_color(frame_bgr, search_rect)
        if col is not None:
            cand = col; src = "color"; self._miss_color_actor = 0
        else:
            self._miss_color_actor += 1

        # 2) TEMPLATE solo se: (a) abbiamo tanti miss colore, oppure (b) ogni tpl_every frame
        run_tpl = (cand is None) and ((self._miss_color_actor >= self.fast_need_tpl_after_miss) or (self._frame_i % self.fast_tpl_every == 0))
        if run_tpl:
            rect = search_rect
            # Global search molto di rado (se ancora nulla e ogni N frame)
            if (cand is None) and (self._frame_i % self.fast_global_every == 0):
                rect = None
            t = self._detect_actor_via_template(frame_bgr, rect)
            if t is not None:
                cand = t; src = "tpl"; self._miss_color_actor = 0

        if cand is None:
            # niente actor: solo restituisco lo scroll compensato e mantengo ema precedente
            self._last_dxdy = (-gdx_px, -gdy_px, self._ema_dx_actor, self._ema_dy_actor)
            return self._last_dxdy

        # --- aggiorna box + ROI hit/death ---
        bx, by, bw, bh = cand[:4]
        if self._actor_box is None:
            self._actor_box = (bx, by, bw, bh)
        else:
            px, py, pw, ph = self._actor_box
            a = self.dyn_ema_alpha
            self._actor_box = (int((1-a)*px + a*bx), int((1-a)*py + a*by),
                               int((1-a)*pw + a*bw), int((1-a)*ph + a*bh))
        self._last_source = src

        sq = self._square_from_box(*self._actor_box, W, H) if self.use_square_roi else list(self._actor_box)
        self.roi["hit_area"]  = sq
        self.roi["death_hud"] = sq

        # --- velocità attore relativa alla camera ---
        ax, ay, aw, ah = self._actor_box
        cx = ax + aw/2.0; cy = ay + ah/2.0
        if self._prev_center is None:
            vdx = vdy = 0.0
        else:
            vdx = float(cx - self._prev_center[0])
            vdy = float(cy - self._prev_center[1])
        self._prev_center = (cx, cy)

        vdx -= gdx_px; vdy -= gdy_px
        if src == "color":
            vdx *= self.color_motion_scale; vdy *= self.color_motion_scale

        if abs(vdx) < self.motion_px_floor: vdx = 0.0
        if abs(vdy) < self.vert_px_floor:   vdy = 0.0

        a = self.actor_alpha
        self._ema_dx_actor = (1 - a) * self._ema_dx_actor + a * vdx
        self._ema_dy_actor = (1 - a) * self._ema_dy_actor + a * vdy
        if abs(self._ema_dx_actor) < max(self.actor_deadband * 4, self.motion_px_floor): self._ema_dx_actor = 0.0
        if abs(self._ema_dy_actor) < max(self.actor_deadband * 4, self.vert_px_floor):   self._ema_dy_actor = 0.0

        self._last_dxdy = (-gdx_px, -gdy_px, self._ema_dx_actor, self._ema_dy_actor)
        return self._last_dxdy

    # ---------- main ----------
    def step(self, frame_bgr) -> GameState:
        import cv2
        now_s = cv2.getTickCount() / cv2.getTickFrequency()

        # --- HP ---
        hp_raw = self.estimate_hp_raw(frame_bgr)
        hp = self._hp_stabilize(hp_raw)

        # --- Motion (dx/dy scroll & actor) ---
        _ = self._dxdy_flow(frame_bgr)
        dx_sc, dy_sc, dx_ac, dy_ac = self._last_dxdy

        # --- HIT flash (una sola chiamata) ---
        strong = self._detect_hit_flash(frame_bgr, now_s)  # aggiorna _last_hit_score/_last_hit_weak e stampa log
        dealt = bool(strong)
        hit_weak = bool(getattr(self, "_last_hit_weak", False))
        hit_score = float(getattr(self, "_last_hit_score", 0.0))

        # === MOVIMENTO ORIZZONTALE ===
        base_thr = self.actor_dx_thr * (self.color_dx_thr_scale if self._last_source == "color" else 1.0)
        thr_enter_r = base_thr * self.thr_enter_scale
        thr_enter_l = base_thr * self.left_dx_thr_scale * self.thr_enter_scale
        thr_exit_r  = base_thr * self.thr_exit_scale
        thr_exit_l  = base_thr * self.left_dx_thr_scale * self.thr_exit_scale

        sgn = 1 if dx_ac > 0 else (-1 if dx_ac < 0 else 0)
        self._dx_sign_hist.append(sgn)

        self._dx_hist.append(float(dx_ac))
        sum_dx = float(sum(self._dx_hist))
        sum_abs = float(sum(abs(v) for v in self._dx_hist))
        dir_ok_r = (sum_dx >=  self.walk_disp_min) and (abs(sum_dx) >= self.walk_dir_ratio * max(1e-6, sum_abs))
        dir_ok_l = (sum_dx <= -self.walk_disp_min) and (abs(sum_dx) >= self.walk_dir_ratio * max(1e-6, sum_abs))

        if (dx_ac >  thr_enter_r and dir_ok_r):
            self._move_pos_streak += 1; self._move_neg_streak = 0
        elif (dx_ac < -thr_enter_l and dir_ok_l):
            self._move_neg_streak += 1; self._move_pos_streak = 0
        else:
            self._move_pos_streak = max(0, self._move_pos_streak - 1)
            self._move_neg_streak = max(0, self._move_neg_streak - 1)

        moved_right = (self._move_pos_streak >= self.move_confirm_n)
        moved_left  = (self._move_neg_streak >= self.move_confirm_n)

        if moved_right and not (dx_ac > thr_exit_r and dir_ok_r):
            if self._move_pos_streak <= self.move_release_n:
                moved_right = False
        if moved_left and not (dx_ac < -thr_exit_l and dir_ok_l):
            if self._move_neg_streak <= self.move_release_n:
                moved_left = False

        # === VERTICALE: salto/caduta ===
        absdy = abs(dy_ac)
        dominates = absdy >= self.vert_dom_ratio * (abs(dx_ac) + 1e-6)
        big_jump = absdy >= max(self.dy_min, self.dy_jump_thr)
        big_fall = absdy >= max(self.dy_min, self.dy_fall_thr)

        if (dominates and big_jump and dy_ac <= -self.dy_jump_thr):
            self._jump_streak += 1
        else:
            self._jump_streak = 0

        if (dominates and big_fall and dy_ac >= self.dy_fall_thr):
            self._fall_streak += 1
        else:
            self._fall_streak = 0

        if (self._jump_streak >= self.jump_confirm_n) or (self._fall_streak >= self.fall_confirm_n):
            jumping = True; falling = (self._fall_streak >= self.fall_confirm_n)
            moved_right = False; moved_left = False
        else:
            jumping = False; falling = False

        # === TOOK DAMAGE: conferma solo drop di 1 cuore ===
        took = False
        if hp >= 0:
            if self._hp_prev_eval is None:
                self._hp_prev_eval = hp
            if hp < self._hp_prev_eval:
                if (self._hp_prev_eval - hp) == 1:
                    self._hp_drop_streak += 1
                    if self._hp_drop_confirm_n <= self._hp_drop_streak:
                        took = True
                        self._hp_prev_eval = hp
                        self._hp_drop_streak = 0
                else:
                    self._hp_prev_eval = hp
                    self._hp_drop_streak = 0
            else:
                if hp > self._hp_prev_eval:
                    self._hp_prev_eval = hp
                self._hp_drop_streak = 0
        else:
            self._hp_prev_eval = None
            self._hp_drop_streak = 0

        # === Pacchetto stato ===
        # Se IL TUO GameState ha campi hit_score/hit_weak, passali:
        return GameState(
            dead=False, hp=hp,
            posed_x=None, posed_y=None,
            dealt_damage=dealt, took_damage=took,
            moved_left=moved_left, moved_right=moved_right,
            jumping=jumping, falling=falling,
            enemy_in_hit_area=False, enemy_bbox=None, hit_roi_motion=0.0,
            # ↓ opzionali se definiti nel dataclass
            hit_score=hit_score, hit_weak=hit_weak,
        )

    @property
    def last_dxdy(self):
        return self._last_dxdy
