# core/config.py
from __future__ import annotations
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEMPLATES = ROOT / "templates"

_DEFAULT = {
    "templates_dir": str(TEMPLATES),
    "capture": {
        "monitor_index": 0,
        "box": {"left": 0, "top": 0, "width": 1920, "height": 1080},
    },
    "roi": {
        "hp_hud": [150, 75, 275, 60],
        # Placeholder: sovrascritto OGNI FRAME dal Recognizer
        "hit_area":  [810, 450, 220, 220],
        "death_hud": [810, 450, 220, 220],
    },
    "recognizer": {
        # Motion / smoothing (meno “appiccicoso” per seguire i salti)
        "scroll_thr": 0.06,
        "actor_dx_thr": 0.060,
        "actor_alpha": 0.75,
        "actor_deadband": 0.035,

        # Legacy compat (ignorati se non usati)
        "actor_min_feats": 10,
        "actor_min_ratio": 0.10,
        "actor_mag_thr": 0.035,
        "actor_min_feats_v": 6,
        "actor_min_ratio_v": 0.05,

        # Jump/fall flags (per logica esterna)
        "vert_dom_ratio": 1.5,
        "dy_min": 0.16,
        "dy_jump_thr": 0.12,
        "dy_fall_thr": 0.18,

        # HP HUD
        "hp_match_thr": 0.74,
        "hp_smooth_n": 7,
        "hp_drop_confirm_n": 4,

        # Hit flash
        "hit_alpha": 0.20,
        "hit_thresh_abs": 38.0,
        "hit_cooldown_s": 0.32,
        "hit_topk_frac": 0.07,
        "hit_topk_alpha": 0.30,
        "hit_topk_delta": 16.0,

        # Tracking attore
        "dyn_hit_area": True,
        "dyn_pad": 90,
        "dyn_min_wh": [200, 160],
        "dyn_max_wh": [420, 320],
        "dyn_ema_alpha": 0.70,   # meno smoothing -> segue meglio in salto
        "use_bias": False,
        "dyn_bias_y_pct": 0.0,
        "dyn_offset_y": 0,
        "dyn_bias_x_pct": 0.0,
        "dyn_offset_x": 0,
        "dyn_max_y_jump": 320,   # spostamento verticale consentito più grande
        "dyn_max_x_jump": 180,

        # Template Hornet (path assoluti)
        "actor_tpl_path": str(TEMPLATES / "hornet.png"),
        "actor_mask_path": str(TEMPLATES / "hornet_mask.png"),
        "actor_scales": [0.45, 1.80, 0.03],
        "actor_match_thr": 0.52,

        # Quadrato unico
        "use_square_roi": True,
        "square_pad_px": 48,
        "square_min_px": 220,
        "square_max_px": 420,
        "square_fixed_side_px": 320,  # 0 = dinamico; >0 = lato fisso consigliato

        # Fallback colore (mantello rosso) — più permissivo in alto e più sensibile
        "use_color_fallback": True,
        "hsv_lower1": [0, 60, 60],    # S/V abbassati per salti/blur
        "hsv_upper1": [10, 255, 255],
        "hsv_lower2": [170, 60, 60],
        "hsv_upper2": [180, 255, 255],
        "min_red_area_px": 90,
        "color_top_cut_pct": 0.10,    # prima era ~0.25: ora accetta blob più in alto

        # Ricerca: sempre più alta per seguire i salti
        "lost_expand_px": 200,        # espansione orizzontale/verticale base
        "search_expand_y_px": 280,    # espansione extra SOLO verticale ogni frame
        "miss_to_expand": 10,
        "lost_max_frames": 300
    },
    "rewards": {
        "forward_scale": 1.0,
        "actor_forward_weight": 0.6,
        "clip_forward": 1.5,
        "forward_only_positive": True,
        "hit_reward": 2.2,
        "took_penalty": -3.0,
        "death_penalty": 0.0,     # ⟵ penalità morte rimossa
        "alive_bonus": 0.0,
        "idle_penalty": -0.010,
        "idle_speed_thr": 0.045,
        "min_jump_speed": 0.065,
        "jump_idle_penalty": -0.020,
        "attack_window_s": 0.28,
        "attack_miss_penalty": -0.25,
        "false_hit_penalty": -0.15,
        "hit_streak_window_s": 2.0,
        "hit_streak_k": 3,
        "hit_streak_bonus": 0.5,
        "require_arm_for_hit": True,
        "took_block_after_hit_s": 0.40,
        "verbose": True,
        "verbose_events": True,
        "verbose_every_s": 1.0,
    },
}

def _deep_update(dst: dict, src: dict) -> dict:
    for k, v in src.items():
        if isinstance(v, dict) and isinstance(dst.get(k), dict):
            _deep_update(dst[k], v)
        else:
            dst[k] = v
    return dst

def load_runtime_config(path: str | None) -> dict:
    cfg = json.loads(json.dumps(_DEFAULT))  # deep copy
    p = Path(path) if path else None
    if p and p.exists():
        try:
            user = json.loads(p.read_text(encoding="utf-8"))
            _deep_update(cfg, user)
        except Exception as e:
            print(f"[WARN] runtime config '{p}' not loaded: {e}")
    return cfg
