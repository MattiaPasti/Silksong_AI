import cv2, numpy as np, sys, os, glob
from pathlib import Path

def resolve_input(path_hint: str) -> Path | None:
    p = Path(path_hint)
    if p.exists():
        return p
    # fallback: cerca hornet.* nella cartella templates
    cand = []
    for ext in ("png","webp","jpg","jpeg"):
        cand += glob.glob(os.path.join("../templates", f"hornet*.{ext}"))
    return Path(cand[0]) if cand else None

def mask_from_alpha(img):
    alpha = img[:,:,3]
    mask = (alpha > 128).astype(np.uint8) * 255
    return mask

def mask_from_bgcolor(img_bgr, border=10, dist_thr=20):
    H, W = img_bgr.shape[:2]
    # campiona i bordi per stimare lo sfondo
    strips = np.vstack([
        img_bgr[:border, :].reshape(-1,3),
        img_bgr[-border:, :].reshape(-1,3),
        img_bgr[:, :border].reshape(-1,3),
        img_bgr[:, -border:].reshape(-1,3),
    ])
    bg = np.median(strips, axis=0).astype(np.float32)  # colore di sfondo stimato
    diff = np.linalg.norm(img_bgr.astype(np.float32) - bg[None,None,:], axis=2)
    mask = (diff > dist_thr).astype(np.uint8) * 255

    # pulizia: chiusura -> apertura, keep largest CC
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5,5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  kernel, iterations=1)

    # tieni il componente con area massima (il corpo)
    num, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if num > 1:
        idx = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])  # ignora label 0
        mask = (labels == idx).astype(np.uint8) * 255
    return mask

def main():
    in_hint = sys.argv[1] if len(sys.argv) > 1 else "templates/hornet.png"
    out_path = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("templates/hornet_mask.png")

    src = resolve_input(in_hint)
    if src is None:
        print(f"[ERROR] Non trovo lo sprite. Metti il file in 'templates/' (es. hornet.png) "
              f"oppure passa il path esplicito. Tentato: {in_hint}")
        # aiuta il debug: lista contenuti
        tdir = Path("../templates")
        if tdir.exists():
            print("[INFO] Contenuto 'templates/':", [p.name for p in tdir.iterdir()])
        sys.exit(1)

    print(f"[INFO] Carico: {src.resolve()}")
    img = cv2.imread(str(src), cv2.IMREAD_UNCHANGED)
    if img is None:
        print("[ERROR] OpenCV non riesce a leggere l'immagine. Controlla path/permessi/formato.")
        sys.exit(1)

    if img.ndim == 3 and img.shape[2] == 4:
        print("[INFO] Rilevato canale alpha → uso alpha come base.")
        mask = mask_from_alpha(img)
    else:
        print("[INFO] Nessun alpha. Provo a stimare la mask dal colore dello sfondo.")
        mask = mask_from_bgcolor(img if img.ndim == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2BGR))

    # rifinitura soft per “body-only”: piccola erosione opzionale
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3,3))
    mask = cv2.erode(mask, kernel, iterations=1)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), mask)
    print(f"[OK] Mask salvata in: {out_path.resolve()} (bianco=usa, nero=ignora)")

if __name__ == "__main__":
    main()
