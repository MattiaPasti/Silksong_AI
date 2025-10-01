# core/utils.py
import cv2

GREEN = (0, 255, 0)
WHITE = (255, 255, 255)

def draw_debug(frame, state, roi_cfg):
    vis = frame.copy()

    for k in ("hp_hud", "hit_area", "death_hud"):
        if k in roi_cfg:
            x, y, w, h = map(int, roi_cfg[k])
            cv2.rectangle(vis, (x, y), (x + w, y + h), (0,255,0), 1)
            cv2.putText(vis, k, (x, y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0,255,0), 1, cv2.LINE_AA)

    hp_txt = "--" if getattr(state, "hp", -1) < 0 else str(state.hp)
    hit_s = getattr(state, "hit_score", 0.0)
    weak  = getattr(state, "hit_weak", False)
    dealt = getattr(state, "dealt_damage", False)
    txt = (
        f"HP:{hp_txt}  DEALT:{dealt} WEAK:{weak}  "
        f"hit_score:{hit_s:.1f}  ML:{state.moved_left} MR:{state.moved_right}"
    )
    cv2.putText(vis, txt, (20, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 1, cv2.LINE_AA)

    return vis
