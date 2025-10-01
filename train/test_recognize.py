# test_recognize.py
import os, sys, time, pathlib
import numpy as np
import cv2

HERE = os.path.abspath(os.path.dirname(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..")) if os.path.basename(HERE).lower() == "train" else HERE
ROOT = os.path.abspath(os.path.normpath(ROOT))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from core.capture import ScreenCapture
from core.recognizer import Recognizer
from core.utils import draw_debug
from core.config import load_runtime_config

CFG_PATH = os.path.join(ROOT, "config", "runtime.json")
CFG = load_runtime_config(CFG_PATH)

BOX = CFG["capture"]["box"]
ROI_CFG = CFG["roi"]

_cfg_templates_dir = CFG.get("templates_dir", "templates")
TEMPLATES_DIR = _cfg_templates_dir
if not os.path.isabs(TEMPLATES_DIR):
    TEMPLATES_DIR = os.path.join(ROOT, _cfg_templates_dir)
TEMPLATES_DIR = os.path.abspath(os.path.normpath(TEMPLATES_DIR))

REC_KW = CFG.get("recognizer", {})

SHOW_WINDOW   = True
PRINT_EVERY_S = 0.20

def _list_monitors():
    try:
        from mss import mss
        s = mss()
        mons = s.monitors[1:] if len(s.monitors) > 1 else [s.monitors[0]]
        return [{"left": m["left"], "top": m["top"], "width": m["width"], "height": m["height"]} for m in mons]
    except Exception:
        return []

def _make_capture(box):
    return ScreenCapture(box=box)

def _status_line(state, dx_actor, dy_actor) -> str:
    if state.dead:
        return "MORTO"

    # PRIORITÀ: prima aria (SALTA/CADE), poi camminata, poi FERMO
    if getattr(state, "jumping", False):
        return "SALTA"
    if getattr(state, "falling", False):
        return "CADE"

    if state.moved_right:
        return "CAMMINA →"
    if state.moved_left:
        return "CAMMINA ←"

    return "FERMO"

def main():
    for name in ("death.png", "hp_heart.png"):
        p = os.path.join(TEMPLATES_DIR, name)
        if not os.path.exists(p):
            print(f"[WARN] Template assente: {p} (ok, continuo lo stesso)")

    cap = _make_capture(BOX)
    rec = Recognizer(ROI_CFG, TEMPLATES_DIR, **REC_KW)

    if SHOW_WINDOW:
        cv2.namedWindow("recognize", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("recognize", 960, 540)
        cv2.moveWindow("recognize", 50, 50)
        overlay_on = True
    else:
        overlay_on = False

    frames = 0
    last_print = 0.0
    t0 = time.time()
    last_snap_i = 0

    print("[test_recognize] START")
    print(f"[CONFIG] capture.box={BOX} | templates_dir={TEMPLATES_DIR}")
    print(f"[CONFIG] recognizer={REC_KW}")
    print("Hotkeys: Q/Esc | O overlay | S snapshot | [ ] / - + soglia hit | 1/2 alpha | C reset EMA | M override monitor\n")

    boxes = _list_monitors()
    mon_idx = None

    while True:
        frame = cap.grab()
        state = rec.step(frame)
        frames += 1

        last = getattr(rec, "_last_dxdy", (0.0, 0.0, 0.0, 0.0))
        if len(last) == 4:
            dx_scroll, dy_scroll, dx_actor, dy_actor = last
        else:
            dx_scroll = last[0] if len(last) > 0 else 0.0
            dy_scroll = last[1] if len(last) > 1 else 0.0
            dx_actor  = last[2] if len(last) > 2 else 0.0
            dy_actor  = last[3] if len(last) > 3 else 0.0

        now = time.time()
        if now - last_print >= PRINT_EVERY_S:
            line = _status_line(state, dx_actor, dy_actor)
            hp_txt = "--" if getattr(state, "hp", -1) < 0 else f"{state.hp:02d}"
            print(f"[STATE] {line} | HP={hp_txt} dead={int(state.dead)}  "
                  f"dx_scroll={dx_scroll:+.0f} dy_scroll={dy_scroll:+.0f}  "
                  f"dx_actor={dx_actor:+.2f} dy_actor={dy_actor:+.2f}")
            last_print = now

        if SHOW_WINDOW:
            vis = frame
            if overlay_on:
                vis = draw_debug(frame, state, ROI_CFG)
                fps = frames / (now - t0 + 1e-9)
                cv2.putText(vis, f"FPS: {fps:.1f}", (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255), 2)
                cv2.putText(vis, f"dx_sc={dx_scroll:+.2f} dy_sc={dy_scroll:+.2f} dx_ac={dx_actor:+.2f} dy_ac={dy_actor:+.2f}",
                            (12, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,255), 2)
            cv2.imshow("recognize", vis)

            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord('q'), ord('Q')):
                break
            elif key in (ord('o'), ord('O')):
                overlay_on = not overlay_on
                print(f"[overlay] {'ON' if overlay_on else 'OFF'}")
            elif key in (ord('s'), ord('S')):
                outdir = os.path.join(ROOT, "_snaps"); pathlib.Path(outdir).mkdir(exist_ok=True)
                path = os.path.join(outdir, f"snap_{last_snap_i:03d}.png")
                cv2.imwrite(path, frame)
                print(f"[snap] salvato {path}")
                last_snap_i += 1
            elif key == ord('['):
                rec.hit_thresh_abs = max(0.0, rec.hit_thresh_abs - 5.0); print(f"[thr] -> {rec.hit_thresh_abs:.1f}")
            elif key == ord(']'):
                rec.hit_thresh_abs += 5.0; print(f"[thr] -> {rec.hit_thresh_abs:.1f}")
            elif key in (ord('-'), ord('_')):
                rec.hit_thresh_abs = max(0.0, rec.hit_thresh_abs - 1.0); print(f"[thr] -> {rec.hit_thresh_abs:.1f}")
            elif key in (ord('+'), ord('=')):
                rec.hit_thresh_abs += 1.0; print(f"[thr] -> {rec.hit_thresh_abs:.1f}")
            elif key == ord('1'):
                rec.hit_alpha = max(0.0, rec.hit_alpha - 0.02); print(f"[alpha] -> {rec.hit_alpha:.2f}")
            elif key == ord('2'):
                rec.hit_alpha = min(1.0, rec.hit_alpha + 0.02); print(f"[alpha] -> {rec.hit_alpha:.2f}")
            elif key in (ord('c'), ord('C')):
                rec._ema_luma = None; print("[ema] reset")
            elif key in (ord('m'), ord('M')) and boxes:
                mon_idx = 0 if mon_idx is None else (mon_idx + 1) % len(boxes)
                box = boxes[mon_idx]
                print(f"[monitor override] uso monitor {mon_idx+1}/{len(boxes)} -> {box['width']}x{box['height']}@({box['left']},{box['top']})")
                cap = _make_capture(box)
                cv2.moveWindow("recognize", max(0, box["left"])+50, max(0, box["top"])+50)

    cv2.destroyAllWindows()
    print("[test_recognize] STOP")

if __name__ == "__main__":
    main()
