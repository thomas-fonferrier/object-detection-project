#!/usr/bin/env python3
"""
Répartit les images annotées en train / val / test (70/15/15), par vidéo entière.

Les images d'une même vidéo se ressemblent trop pour être séparées entre deux splits.
Parmi toutes les répartitions possibles, le script garde celle où chaque classe est la
mieux équilibrée. Le résultat est donc toujours le même pour un même export.

Exemple :
  python scripts/make_splits.py data/annotations/export_final_corrige.zip \
      --images data/annotations/lot_210/images
"""

from __future__ import annotations

import argparse
import shutil
import zipfile
from collections import Counter
from itertools import combinations
from pathlib import Path

CLASSES = ["player", "court", "stands", "basket", "advertising"]
SHARE = 0.15  # part de val et de test
SPLITS = Path("data/splits")


def read_export(path: Path) -> dict[str, str]:
    """Labels de l'export CVAT « YOLO 1.1 » : {radical de l'image: contenu du .txt}."""
    with zipfile.ZipFile(path) as z:
        names = z.read("obj.names").decode().split()
        if names != CLASSES:
            raise SystemExit(f"Classes inattendues dans l'export : {names}")
        return {
            Path(n).stem: z.read(n).decode()
            for n in z.namelist()
            if n.startswith("obj_train_data/") and n.endswith(".txt")
        }


def video(stem: str) -> str:
    """nba_<videoid>_<nnnn> -> videoid (qui peut lui-même contenir des « _ »)."""
    return stem.removeprefix("nba_").rsplit("_", 1)[0]


def choose(labels: dict[str, str]) -> dict[str, str]:
    """Associe chaque vidéo à un split."""
    counts: dict[str, Counter] = {}
    for stem, text in sorted(labels.items()):
        c = counts.setdefault(video(stem), Counter())
        c["images"] += 1
        c.update(line.split()[0] for line in text.splitlines() if line.strip())
    total = sum(counts.values(), Counter())
    n = max(1, round(SHARE * len(counts)))

    def gap(videos: tuple[str, ...]) -> float:
        part = sum((counts[v] for v in videos), Counter())
        return max(abs(part[k] / total[k] - SHARE) for k in total)

    groups = sorted((gap(g), g) for g in combinations(sorted(counts), n))
    pairs = ((max(a, b), a + b, g, h) for (a, g), (b, h) in combinations(groups, 2) if not set(g) & set(h))
    _, _, test, val = min(pairs)
    return {v: "test" if v in test else "val" if v in val else "train" for v in counts}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("export", type=Path, help="export CVAT au format YOLO 1.1 (.zip)")
    parser.add_argument("--images", type=Path, default=Path("data/raw/images"))
    args = parser.parse_args()

    # Aucune boîte = image écartée.
    labels = {s: t for s, t in read_export(args.export).items() if t.strip()}
    missing = [s for s in labels if not (args.images / f"{s}.jpg").exists()]
    if missing:
        raise SystemExit(f"Images introuvables dans {args.images} : {missing}")
    if any(SPLITS.glob("*/*/nba_*")):
        raise SystemExit(f"{SPLITS} contient déjà des images ou des labels : les retirer avant de relancer.")

    split_of = choose(labels)
    boxes = {s: Counter() for s in ("train", "val", "test")}
    images = Counter()
    for stem, text in labels.items():
        split = split_of[video(stem)]
        for kind in ("images", "labels"):
            (SPLITS / split / kind).mkdir(parents=True, exist_ok=True)
        shutil.copy2(args.images / f"{stem}.jpg", SPLITS / split / "images")
        (SPLITS / split / "labels" / f"{stem}.txt").write_text(text, encoding="utf-8")
        images[split] += 1
        boxes[split].update(int(line.split()[0]) for line in text.splitlines() if line.strip())

    for split, count in boxes.items():
        detail = ", ".join(f"{name} {count[i]}" for i, name in enumerate(CLASSES))
        print(f"{split:5} {images[split]:4} images | {detail}")
        print(f"      vidéos : {', '.join(v for v, s in sorted(split_of.items()) if s == split)}")


if __name__ == "__main__":
    main()
