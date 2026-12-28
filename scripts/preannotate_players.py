#!/usr/bin/env python3
"""
Pré-annote les joueurs (classe 0) avec un YOLO pré-entraîné sur COCO, au format YOLO.

Les personnes dont les pieds ne touchent pas le parquet (public, banc) sont écartées.
Les arbitres sont conservés : à supprimer à la main, comme toute erreur de détection.

Dépendance : pip install ultralytics

Exemples :
  python scripts/preannotate_players.py
  python scripts/preannotate_players.py --pattern "nba_8Glk*.jpg" --preview apercus
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

IMAGES = Path("data/raw/images")
OUT = Path("data/annotations/preannotations")


def court_mask(img: np.ndarray) -> np.ndarray:
    """Masque approché du parquet : enveloppe des grandes zones claires et peu texturées."""
    h, w = img.shape[:2]
    small = cv2.resize(img, (320, 180), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    texture = cv2.blur(cv2.morphologyEx(gray, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)), (5, 5))
    # le max des canaux garde les raquettes bleues ou rouges, sombres en niveaux de gris
    smooth = ((texture < 28) & (small.max(axis=2) > 70)).astype(np.uint8)
    smooth = cv2.morphologyEx(smooth, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, labels, stats, centroids = cv2.connectedComponentsWithStats(smooth)
    # lignes et raquettes découpent le parquet : on réunit les morceaux, sauf panneaux (hauts ou étroits)
    parts = [
        i
        for i in range(1, n)
        if stats[i, cv2.CC_STAT_AREA] > 250 and stats[i, cv2.CC_STAT_HEIGHT] > 14 and centroids[i][1] > 0.33 * 180
    ]
    mask = np.zeros_like(smooth)
    if parts:
        contours, _ = cv2.findContours(np.isin(labels, parts).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.fillPoly(mask, [cv2.convexHull(np.vstack(contours))], 1)
    return cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)


def on_court(box: np.ndarray, mask: np.ndarray) -> bool:
    """Vrai si le bas de la boîte (les pieds) est sur le parquet."""
    h, w = mask.shape
    x1, y1, x2, y2 = box
    if y2 - y1 < 0.07 * h or y2 - y1 < 0.9 * (x2 - x1):  # têtes du public, boîtes couchées
        return False
    if y2 - y1 > 0.4 * h:  # gros plan : les pieds sont souvent hors cadre
        return True
    y = int(min(y2, h - 1))
    feet = mask[max(y - 8, 0) : y + 1, int(max(x1, 0)) : int(min(x2, w - 1)) + 1]
    return feet.size > 0 and feet.mean() > 0.5


def main() -> None:
    p = argparse.ArgumentParser(description="Pré-annotation des joueurs au format YOLO.")
    p.add_argument("--pattern", default="*.jpg", help="Filtre sur les noms d'images")
    p.add_argument("--model", default="yolo11m.pt", help="Poids YOLO pré-entraînés COCO")
    p.add_argument("--conf", type=float, default=0.3, help="Seuil de confiance")
    p.add_argument("--out", type=Path, default=OUT, help="Dossier des labels")
    p.add_argument("--preview", type=Path, default=None, help="Dossier d'aperçus avec les boîtes (optionnel)")
    args = p.parse_args()

    paths = sorted(IMAGES.glob(args.pattern))
    if not paths:
        raise SystemExit(f"Aucune image pour {args.pattern} dans {IMAGES}")
    args.out.mkdir(parents=True, exist_ok=True)
    if args.preview:
        args.preview.mkdir(parents=True, exist_ok=True)

    model = YOLO(args.model)
    total = 0
    for path in paths:
        img = cv2.imread(str(path))
        h, w = img.shape[:2]
        boxes = model.predict(img, imgsz=1280, conf=args.conf, iou=0.6, classes=[0], verbose=False)[0].boxes.xyxy.numpy()
        mask = court_mask(img)
        kept = [b for b in boxes if on_court(b, mask)]
        lines = [
            f"0 {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}"
            for x1, y1, x2, y2 in kept
        ]
        (args.out / f"{path.stem}.txt").write_text("".join(line + "\n" for line in lines), encoding="utf-8")
        total += len(kept)
        if args.preview:
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(img, contours, -1, (0, 255, 255), 2)
            for x1, y1, x2, y2 in np.array(kept, dtype=int).reshape(-1, 4):
                cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.imwrite(str(args.preview / path.name), img)

    print(f"{len(paths)} image(s), {total} boîte(s), {total / len(paths):.1f} par image, dans {args.out}")


if __name__ == "__main__":
    main()
