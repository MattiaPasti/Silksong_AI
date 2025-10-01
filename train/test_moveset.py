# --- add project root to sys.path (DEVE stare prima degli import) ---
import os, sys
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
# --- end patch ---

# test_moveset.py
# Esegue ogni Action del Moveset lentamente, stampando cosa invia.
# Usa la keymap (anche da keys.yml se l'hai configurata in InputDriver).

import os, sys, time
ROOT = os.path.abspath(os.path.dirname(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from core.moveset import Moveset
from core.input_driver import InputDriver

PAUSE_BETWEEN = 0.9   # pausa tra un'azione e la successiva (secondi)
REPEAT = 2            # quante volte ripetere l'intera sequenza
PRINT_KEYMAP = True   # stampa la mappa tasti caricata

def main():
    drv = InputDriver(keymap_file="keys.yml")
    mv = Moveset()
    actions = mv.list_actions()

    if PRINT_KEYMAP:
        print("== KEYMAP ==")
        for logical, phys in drv.keymap.items():
            print(f"  {logical:>10s} -> {phys}")
        print()

    print("== SEQUENZA AZIONI ==")
    for r in range(1, REPEAT+1):
        print(f"\n-- Round {r}/{REPEAT} --")
        for aid in actions:
            spec = mv.to_low_level(aid)
            keys = [drv.keymap.get(k, k) for k in spec.keys]
            print(f"[{aid.name:<11}] keys={spec.keys} -> phys={keys}  hold={spec.hold_ms}ms  cd={spec.cooldown_ms}ms")
            # invio reale:
            if spec.keys:
                drv.press_combo(spec.keys, spec.hold_ms)
            if spec.cooldown_ms:
                time.sleep(spec.cooldown_ms / 1000.0)
            time.sleep(PAUSE_BETWEEN)

    print("\n✅ Test completato.")

if __name__ == "__main__":
    main()
