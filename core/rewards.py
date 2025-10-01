# core/rewards.py
# Ricompense AI Silksong con HP a 5 cuori:
# - perdita 1 cuore -> -1.0
# - recupero 1 cuore -> +0.2 (1/5), con anti-exploit per refill massivi
from dataclasses import dataclass, asdict
from typing import Dict, Tuple, Optional, Deque
from collections import deque
import time

try:
    from core.moveset import ActionID
except Exception:
    class ActionID:
        ATTACK = "ATTACK"
        SHORT_JUMP = "SHORT_JUMP"
        LONG_JUMP = "LONG_JUMP"
        WALK_LEFT = "WALK_LEFT"
        WALK_RIGHT = "WALK_RIGHT"

@dataclass
class RewardCfg:
    forward_scale: float = 1.0
    actor_forward_weight: float = 0.6
    clip_forward: float = 1.5
    forward_only_positive: bool = True

    hit_reward: float = 3.0
    took_penalty: float = -3.0          # legacy, sovrascritto dal drop HP
    death_penalty: float = -20.0
    alive_bonus: float = 0.0

    idle_penalty: float = -0.01
    idle_speed_thr: float = 0.04
    min_jump_speed: float = 0.06
    jump_idle_penalty: float = -0.02

    idle_streak_s: float = 2.0
    idle_streak_penalty: float = -0.05

    attack_window_s: float = 0.30
    attack_miss_penalty: float = -0.20

    hit_streak_window_s: float = 2.0
    hit_streak_k: int = 3
    hit_streak_bonus: float = 0.5

    use_hit_area_gate: bool = True
    hit_area: Tuple[int, int, int, int] = (810, 450, 300, 300)
    false_hit_penalty: float = -0.10

    long_jump_bonus: float = 0.50
    long_jump_dx_min: float = 0.12
    long_jump_dy_min: float = 0.10

    osc_window_s: float = 8.0
    osc_range_thr: float = 0.30
    osc_min_dir_changes: int = 8
    osc_penalty: float = -0.20
    osc_cooldown_s: float = 6.0

    # --- gating & protezione ---
    require_arm_for_hit: bool = True
    took_block_after_hit_s: float = 0.40

    # --- HP a 5 cuori ---
    hp_max: int = 5
    heart_loss_penalty: float = -1.0   # 1 cuore perso = -1
    heart_heal_reward: float = +0.2    # 1 cuore recuperato = +1/5
    heal_bulk_block_s: float = 2.0     # blocca premi dopo refill massivo/respawn

    verbose: bool = True
    verbose_events: bool = True
    verbose_every_s: float = 1.0

def load_reward_cfg(d: Dict) -> RewardCfg:
    base = RewardCfg()
    if isinstance(d, dict):
        for k, v in d.items():
            if hasattr(base, k):
                setattr(base, k, v)
    return base

class Rewarder:
    def __init__(self, cfg: RewardCfg):
        self.cfg = cfg
        self.reset()

    def reset(self):
        self._attack_armed_until: float = 0.0
        self._hit_times: Deque[float] = deque()
        self._last_obs_t: Optional[float] = None

        self._idle_run_dur: float = 0.0
        self._idle_active: bool = False

        self._x_pos: float = 0.0
        self._x_hist: Deque[Tuple[float, float]] = deque()

        self._c_hits = 0
        self._c_took = 0
        self._c_deaths = 0
        self._c_miss = 0
        self._c_combo = 0
        self._cum_reward = 0.0
        self._last_heartbeat_t = 0.0

        self._last_true_hit_t: float = 0.0

        # stato HP
        self._prev_hp: Optional[int] = None
        self._heal_block_until: float = 0.0

    def _now(self) -> float: return time.time()

    def _evt(self, msg: str):
        if self.cfg.verbose and self.cfg.verbose_events:
            print(msg, flush=False)

    def _heartbeat(self, now: float):
        if not self.cfg.verbose: return
        if (now - self._last_heartbeat_t) >= max(0.1, self.cfg.verbose_every_s):
            print(f"[RWD] ΣR={self._cum_reward:+.2f} | hits={self._c_hits} combo={self._c_combo} miss={self._c_miss} took={self._c_took} deaths={self._c_deaths}", flush=False)
            self._last_heartbeat_t = now

    @staticmethod
    def _intersects(a: Tuple[int,int,int,int], b: Tuple[int,int,int,int]) -> bool:
        ax, ay, aw, ah = a; bx, by, bw, bh = b
        return not (ax+aw <= bx or bx+bw <= ax or ay+ah <= by or by+bh <= ay)

    def compute(self, state, last_dxdy: Tuple[float, float, float, float], action_id=None, now: Optional[float] = None, step_i: Optional[int] = None):
        if now is None: now = self._now()
        dt = 0.05 if self._last_obs_t is None else max(0.0, now - self._last_obs_t)
        self._last_obs_t = now

        dx_sc, dy_sc, dx_ac, dy_ac = (0.0, 0.0, 0.0, 0.0)
        if last_dxdy and len(last_dxdy) >= 4:
            dx_sc, dy_sc, dx_ac, dy_ac = last_dxdy

        # 1) Avanzamento
        self._x_pos += dx_sc
        self._x_hist.append((now, self._x_pos))
        while self._x_hist and now - self._x_hist[0][0] > self.cfg.osc_window_s:
            self._x_hist.popleft()

        fwd_raw = dx_sc + self.cfg.actor_forward_weight * dx_ac
        fwd = max(0.0, fwd_raw) if self.cfg.forward_only_positive else fwd_raw
        r_fwd = self.cfg.forward_scale * max(-self.cfg.clip_forward, min(self.cfg.clip_forward, fwd))
        if self.cfg.verbose and r_fwd > 0.1:
            self._evt(f"[RWD] step={step_i} forward +{r_fwd:.2f} (dx_sc={dx_sc:+.2f}, dx_ac={dx_ac:+.2f})")

        # 2) HIT/TOOK gating
        enemy_ok = True  # usare hit_area gate se disponibile
        if action_id == getattr(ActionID, "ATTACK", "ATTACK"):
            self._attack_armed_until = max(self._attack_armed_until, now + self.cfg.attack_window_s)

        hit_flag = bool(getattr(state, "dealt_damage", False))
        r_hit = 0.0
        armed_ok = (now <= self._attack_armed_until) if self.cfg.require_arm_for_hit else True

        if hit_flag and enemy_ok and armed_ok:
            r_hit = self.cfg.hit_reward
            self._c_hits += 1
            self._hit_times.append(now)
            self._last_true_hit_t = now
            self._attack_armed_until = 0.0
            self._evt(f"[RWD] step={step_i} HIT +{r_hit:.2f}")
        elif hit_flag and not armed_ok:
            r_hit += self.cfg.false_hit_penalty
            self._c_miss += 1
            self._evt(f"[RWD] step={step_i} HIT IGNORED {self.cfg.false_hit_penalty:+.2f} (not armed)")

        r_miss = 0.0
        if self._attack_armed_until and now > self._attack_armed_until:
            r_miss += self.cfg.attack_miss_penalty
            self._attack_armed_until = 0.0
            self._c_miss += 1
            self._evt(f"[RWD] step={step_i} ATTACK MISS {r_miss:.2f}")

        # Took legacy (sostituito dal drop HP se presente)
        r_took = 0.0
        recent_true_hit = (now - getattr(self, "_last_true_hit_t", 0.0)) <= self.cfg.took_block_after_hit_s
        if getattr(state, "took_damage", False) and not recent_true_hit:
            r_took = self.cfg.took_penalty

        # 2-bis) HP
        r_hp = 0.0
        hp = getattr(state, "hp", -1)
        if hp >= 0:
            if self._prev_hp is None:
                self._prev_hp = hp
            delta = hp - self._prev_hp
            if delta < 0:
                lost = -delta
                r_hp += self.cfg.heart_loss_penalty * lost
                r_took = 0.0  # rispettare la regola -1/heart
                self._c_took += int(lost)
                self._evt(f"[RWD] step={step_i} HP DROP {lost} → {r_hp:.2f}")
            elif delta > 0:
                if now < self._heal_block_until:
                    self._evt(f"[RWD] step={step_i} HEAL IGNORED (block)")
                elif delta >= 2 or (hp == self.cfg.hp_max and delta >= 1):
                    self._heal_block_until = now + self.cfg.heal_bulk_block_s
                    self._evt(f"[RWD] step={step_i} HEAL REFILL IGNORED (bulk + block {self.cfg.heal_bulk_block_s:.1f}s)")
                else:
                    r_hp += self.cfg.heart_heal_reward  # al max 1 cuore/step
                    self._evt(f"[RWD] step={step_i} HEAL +{r_hp:.2f}")
            self._prev_hp = hp

        r_dead = self.cfg.death_penalty if getattr(state, "dead", False) else 0.0
        r_alive = self.cfg.alive_bonus if not getattr(state, "dead", False) else 0.0
        if r_dead:
            self._c_deaths += 1
            self._evt(f"[RWD] step={step_i} DEATH {r_dead:.2f}")
            self._heal_block_until = now + self.cfg.heal_bulk_block_s

        # 3) Combo
        r_combo = 0.0
        W = self.cfg.hit_streak_window_s
        while self._hit_times and (now - self._hit_times[0]) > W:
            self._hit_times.popleft()
        if len(self._hit_times) >= self.cfg.hit_streak_k:
            r_combo += self.cfg.hit_streak_bonus
            self._c_combo += 1
            self._evt(f"[RWD] step={step_i} COMBO +{r_combo:.2f} (hits_in_W={len(self._hit_times)})")

        # 4) Idle
        speed = abs(dx_sc) + 0.5 * abs(dx_ac)
        r_idle = 0.0
        if speed < self.cfg.idle_speed_thr:
            if not self._idle_active:
                self._idle_active = True; self._idle_start_t = now
                self._evt(f"[RWD] step={step_i} IDLE start")
            self._idle_run_dur = now - self._idle_start_t
            r_idle += self.cfg.idle_penalty * dt
        else:
            if self._idle_active:
                self._idle_active = False
                self._evt(f"[RWD] step={step_i} IDLE end (dur={self._idle_run_dur:.2f}s)")
            self._idle_run_dur = 0.0

        r_idle_streak = 0.0
        if self._idle_active and self._idle_run_dur >= self.cfg.idle_streak_s:
            r_idle_streak += self.cfg.idle_streak_penalty

        r_jump_idle = 0.0
        jumping = bool(getattr(state, "jumping", False))
        if jumping and speed < self.cfg.min_jump_speed:
            r_jump_idle += self.cfg.jump_idle_penalty

        # 5) Long jump utile
        r_longjump = 0.0
        if (dy_sc > self.cfg.long_jump_dy_min) and (dx_sc > self.cfg.long_jump_dx_min):
            r_longjump += self.cfg.long_jump_bonus

        # 6) Oscillazione
        r_osc = 0.0
        if len(self._x_hist) >= 2:
            xs = [x for (_, x) in self._x_hist]
            if (max(xs) - min(xs)) < self.cfg.osc_range_thr:
                dirs = []
                for i in range(1, len(self._x_hist)):
                    dx = self._x_hist[i][1] - self._x_hist[i-1][1]
                    dirs.append(1 if dx > 0 else (-1 if dx < 0 else 0))
                changes = sum(1 for i in range(1, len(dirs)) if dirs[i] != 0 and dirs[i-1] != 0 and dirs[i] != dirs[i-1])
                if (changes >= self.cfg.osc_min_dir_changes) and (now - getattr(self, "_last_osc_penalty_t", 0.0) >= self.cfg.osc_cooldown_s):
                    r_osc += self.cfg.osc_penalty
                    self._last_osc_penalty_t = now
                    self._evt(f"[RWD] step={step_i} OSC {r_osc:.2f}")

        reward = (r_fwd + r_hit + r_combo + r_miss + r_took + r_dead + r_alive
                  + r_idle + r_idle_streak + r_jump_idle + r_longjump + r_osc
                  + r_hp)

        self._cum_reward += reward
        self._heartbeat(now)

        info = {
            "r_forward": r_fwd, "r_hit": r_hit, "r_combo": r_combo, "r_miss": r_miss,
            "r_took": r_took, "r_dead": r_dead, "r_alive": r_alive,
            "r_idle": r_idle, "r_idle_streak": r_idle_streak, "r_jump_idle": r_jump_idle,
            "r_longjump": r_longjump, "r_osc": r_osc, "r_hp": r_hp,
            "fwd_raw": fwd_raw, "dx_scroll": dx_sc, "dx_actor": dx_ac, "dy_actor": dy_ac,
            "hits_in_W": len(self._hit_times), "W": self.cfg.hit_streak_window_s,
            "idle_run_dur": getattr(self, "_idle_run_dur", 0.0),
            "cfg": asdict(self.cfg),
        }
        return float(reward), info
