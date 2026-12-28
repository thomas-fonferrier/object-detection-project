#!/usr/bin/env python3
"""
Pré-annote le parquet (1), les gradins (2) et les publicités (4), au format YOLO.

Parquet : zone lisse du sol. Gradins : public au-dessus et en dessous du parquet.
Publicités : Grounding DINO (détection guidée par du texte). Le panier reste à tracer
à la main : ce modèle le confond avec le chronomètre et les logos.
Les images déjà traitées sont sautées : relancer la commande reprend où elle s'est arrêtée.

Dépendance : pip install transformers

Exemple :
  python scripts/preannotate_scene.py --images data/annotations/lot_210/images
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

from preannotate_players import court_mask

MODEL = "IDEA-Research/grounding-dino-tiny"
PROMPT = "advertising banner. billboard. sponsor sign. led advertising board."
COURT, STANDS, ADVERTISING = 1, 2, 4


def court_and_stands(img: np.ndarray) -> tuple[list[tuple[int, list[float]]], float]:
    """Boîtes du parquet et des gradins, et ordonnée du haut du parquet."""
    h, w = img.shape[:2]
    mask = court_mask(img)
    if mask.mean() < 0.1:  # gros plan : pas assez de sol visible
        return [], 0.6 * h
    x, y, cw, ch = cv2.boundingRect(mask)
    # le masque s'arrête un peu avant les bords de l'image
    x1 = 0 if x < 0.1 * w else x
    x2 = w if x + cw > 0.9 * w else x + cw
    boxes = [(COURT, [x1, y, x2, y + ch])]
    if cw > 0.6 * w and y > 0.12 * h:  # plan large ; sinon vue du dessus ou rapprochée
        boxes.append((STANDS, [0, 0, w, y]))
        columns = mask.any(axis=0)
        bottoms = (h - mask[::-1].argmax(axis=0))[columns]
        top = min(np.percentile(bottoms, 10), y + ch - 20)
        if top < 0.93 * h:
            boxes.append((STANDS, [0, top, w, h]))
    return boxes, y


def contains(a: list[float], b: list[float], tol: float = 9) -> bool:
    return a[0] <= b[0] + tol and a[1] <= b[1] + tol and a[2] >= b[2] - tol and a[3] >= b[3] - tol


def iou(a: list[float], b: list[float]) -> float:
    inter = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def advertising(img: np.ndarray, court_top: float, processor, model) -> list[tuple[int, list[float]]]:
    h, w = img.shape[:2]
    inputs = processor(images=Image.fromarray(img[:, :, ::-1]), text=PROMPT, return_tensors="pt")
    with torch.no_grad():
        outputs = model(**inputs)
    found = processor.post_process_grounded_object_detection(
        outputs, inputs.input_ids, threshold=0.2, text_threshold=0.2, target_sizes=[(h, w)]
    )[0]
    kept: list[list[float]] = []
    for i in found["scores"].argsort(descending=True):
        box = found["boxes"][i].tolist()
        # sous le haut du parquet : bandeau du score ou logos peints ; trop haut ou étroit : autre chose
        if box[3] > court_top + 0.055 * h or box[3] - box[1] > 0.15 * h or box[2] - box[0] < 0.03 * w:
            continue
        if all(iou(box, k) < 0.5 and not contains(box, k) and not contains(k, box) for k in kept):
            kept.append(box)
    return [(ADVERTISING, b) for b in kept]


def main() -> None:
    p = argparse.ArgumentParser(description="Pré-annotation du parquet, des gradins et des publicités.")
    p.add_argument("--images", type=Path, default=Path("data/raw/images"), help="Dossier des images")
    p.add_argument("--pattern", default="*.jpg", help="Filtre sur les noms d'images")
    p.add_argument("--out", type=Path, default=Path("data/annotations/preannotations_scene"), help="Dossier des labels")
    args = p.parse_args()

    paths = sorted(args.images.glob(args.pattern))
    if not paths:
        raise SystemExit(f"Aucune image pour {args.pattern} dans {args.images}")
    args.out.mkdir(parents=True, exist_ok=True)
    processor = AutoProcessor.from_pretrained(MODEL)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(MODEL).eval()

    for path in paths:
        target = args.out / f"{path.stem}.txt"
        if target.exists():
            continue
        img = cv2.imread(str(path))
        h, w = img.shape[:2]
        boxes, court_top = court_and_stands(img)
        boxes += advertising(img, court_top, processor, model)
        lines = []
        for c, (x1, y1, x2, y2) in boxes:
            x1, x2 = max(x1, 0), min(x2, w)
            y1, y2 = max(y1, 0), min(y2, h)
            lines.append(f"{c} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}\n")
        target.write_text("".join(lines), encoding="utf-8")
    print(f"{len(paths)} image(s) traitée(s), labels dans {args.out}")


if __name__ == "__main__":
    main()
