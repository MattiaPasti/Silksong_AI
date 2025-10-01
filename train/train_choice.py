# train/train_choice.py
# Entry-point training che usa la config condivisa (monitor/ROI/parametri).
# Checkpoint ogni 10_000 step e ripresa da zip in root o in ./checkpoints/.

# --- add project root to sys.path (DEVE stare prima degli import) ---
import os, sys
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
# --- end patch ---

import glob
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.logger import configure
from stable_baselines3.common.callbacks import BaseCallback, CallbackList

from core.env import SilksongEnv
from core.moveset import Moveset
from core.input_driver import InputDriver
from core.capture import ScreenCapture
from core.recognizer import Recognizer
from core.config import load_runtime_config

# carica config condivisa
CFG_PATH = os.path.join(ROOT, "config", "runtime.json")
CFG = load_runtime_config(CFG_PATH)
BOX = CFG["capture"]["box"]
ROI_CFG = CFG["roi"]
TEMPLATES_DIR = os.path.join(ROOT, CFG.get("templates_dir", "templates"))
REC_KW = CFG.get("recognizer", {})

def make_env():
    moveset = Moveset()
    inputd = InputDriver(keymap_file="keys.yml")  # se non usi keys.yml, la classe gestisce default
    cap = ScreenCapture(box=BOX)
    rec = Recognizer(
        ROI_CFG, TEMPLATES_DIR,
        scroll_thr     = REC_KW.get("scroll_thr", 0.15),
        hit_alpha      = REC_KW.get("hit_alpha", 0.12),
        hit_thresh_abs = REC_KW.get("hit_thresh_abs", 30.0),
        hit_cooldown_s = REC_KW.get("hit_cooldown_s", 0.18),
        actor_dx_thr   = REC_KW.get("actor_dx_thr", 0.12),

        # << parametri avanzati dal runtime.json >>
        actor_alpha     = REC_KW.get("actor_alpha", 0.35),
        actor_deadband  = REC_KW.get("actor_deadband", 0.05),
        actor_min_feats = REC_KW.get("actor_min_feats", 5),
        actor_min_ratio = REC_KW.get("actor_min_ratio", 0.05),
        actor_mag_thr   = REC_KW.get("actor_mag_thr", 0.08),
    )
    return SilksongEnv(moveset, inputd, cap, rec)

# ---- callbacks ----
class ProgressCallback(BaseCallback):
    def __init__(self, check_freq=5000, verbose=1):
        super().__init__(verbose); self.check_freq = check_freq
    def _on_step(self) -> bool:
        if self.num_timesteps % self.check_freq == 0:
            logs = self.model.logger.name_to_value
            rew = logs.get("rollout/ep_rew_mean"); length = logs.get("rollout/ep_len_mean")
            if (rew is not None) and (length is not None):
                print(f"\n[PROGRESSO] Step {self.num_timesteps:,}")
                print(f"  ➜ Reward medio/episodio: {rew:.2f}")
                print(f"  ➜ Lunghezza media episodio: {length:.1f} step")
        return True

class CheckpointCallback(BaseCallback):
    def __init__(self, save_freq=10_000, save_dir="./checkpoints"):
        super().__init__(); self.save_freq = save_freq; self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)
    def _on_step(self) -> bool:
        if self.num_timesteps % self.save_freq == 0:
            path = os.path.join(self.save_dir, f"ppo_silksong_{self.num_timesteps}.zip")
            self.model.save(path)
            print(f"💾 Checkpoint salvato: {path}")
        return True

def find_models():
    here = sorted(glob.glob("*.zip"))
    ckpt = sorted(glob.glob(os.path.join("checkpoints", "*.zip")))
    return here + ckpt

if __name__ == "__main__":
    print(f"[CONFIG] templates_dir={TEMPLATES_DIR}")
    print(f"[CONFIG] capture.box={BOX}")
    print(f"[CONFIG] roi keys={list(ROI_CFG.keys())}")
    print(f"[CONFIG] recognizer={REC_KW}")

    # Device preferito
    use_cuda = torch.cuda.is_available()
    device = "cuda" if use_cuda else "cpu"
    print(f"[DEVICE] Torch CUDA available: {use_cuda} -> uso device: {device}")

    env = DummyVecEnv([make_env])

    models = find_models()
    print("=== Training Silksong PPO ===")
    print("Modelli trovati:", models if models else "nessuno (.zip)")

    print("1) Nuovo training (reset da zero)")
    print("2) Continua da modello salvato")
    choice = input("Seleziona (1/2): ").strip()

    try:
        ts = int(input("Quanti timesteps? (es. 200000): ").strip())
    except Exception:
        ts = 200_000
        print("Usati timesteps di default:", ts)

    if choice == "2" and models:
        default = models[-1]
        print("\nQuale modello vuoi caricare?")
        for i, m in enumerate(models, 1):
            tag = " (ultimo checkpoint)" if m == default else ""
            print(f"{i}) {m}{tag}")
        sel = input(f"Seleziona numero (invio = {len(models)}): ").strip()
        try:
            idx = int(sel) if sel else len(models)
            model_name = models[idx-1]
        except Exception:
            model_name = default
        print(f"➡️ Carico {model_name}...")
        # IMPORTANTE: forza device anche quando si carica
        model = PPO.load(model_name, env=env, device=device, print_system_info=True)
    else:
        if choice == "2":
            print("⚠️ Nessun modello trovato: creo un nuovo modello...")
        else:
            print("➡️ Creo un nuovo modello...")
        model = PPO(
            "CnnPolicy", env,
            verbose=1,
            n_steps=1024,
            batch_size=256,
            learning_rate=3e-4,
            clip_range=0.2,
            tensorboard_log="./ppo_silksong_tb/",
            device=device,   # << forza GPU se disponibile
        )

    new_logger = configure("./ppo_silksong_logs/", ["stdout", "csv", "tensorboard"])
    model.set_logger(new_logger)
    callbacks = CallbackList([ProgressCallback(5000), CheckpointCallback(10_000)])

    print(f"[DEVICE] Modello su: {model.device}")
    model.learn(total_timesteps=ts, callback=callbacks)

    model.save("ppo_silksong.zip")
    print("✅ Modello finale salvato: ppo_silksong.zip")
