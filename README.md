# Détection d'objets — images de matchs NBA

Projet SISE, Deep Learning for Computer Vision 2026/2027.

Détecter, par boîtes englobantes, les éléments d'un match : joueurs, parquet, gradins, panier et panneaux publicitaires. L'architecture est un CNN existant, adapté par finetuning sur ce jeu.

## Classes

| Id | Nom | Rôle |
|----|-----|------|
| 0 | joueur | joueurs sur le terrain |
| 1 | parquet | surface du terrain |
| 2 | gradins | tribunes et spectateurs |
| 3 | panier | cercle, planche et structure |
| 4 | publicité | panneaux et affichages |

Pas de classe fond : en détection, le fond correspond à l'absence de boîte. Détail dans `configs/nba_detection.yaml`.

## Arborescence

```
.
├── Project_SISE_2026_2027.pdf   # sujet
├── README.md
├── requirements.txt
├── configs/
│   └── nba_detection.yaml       # classes, splits, hyperparamètres
├── data/
│   ├── raw/images/              # images originales
│   ├── annotations/             # exports bruts (COCO, VOC, …) optionnels
│   └── splits/
│       ├── train/{images,labels}
│       ├── val/{images,labels}
│       └── test/{images,labels}
├── notebooks/
│   ├── 01_entrainement.ipynb    # finetuning sur train, suivi sur val
│   └── 02_evaluation.ipynb      # meilleur modèle sur le test
├── src/                         # chargement, modèle, métriques, figures
├── scripts/                     # préparation des splits, export de l'archive
├── models/checkpoints/          # poids du meilleur modèle
├── outputs/
│   ├── figures/qualitatif/      # réussites et erreurs pour le rapport
│   ├── metrics/                 # mAP, précision, rappel
│   └── logs/
└── report/                      # rapport PDF, 10 pages maximum
```

Labels YOLO : un `.txt` par image, une ligne `class_id x_center y_center width height` (normalisé) par boîte. Voir `data/README.md`.

## Livrables du sujet

- `notebooks/01_entrainement.ipynb` : entraînement ou adaptation du modèle.
- `notebooks/02_evaluation.ipynb` : évaluation du meilleur modèle sur le jeu de test.
- `report/` : rapport PDF (10 pages maximum) — architecture, hyperparamètres et leurs justifications, résultats quantitatifs du finetuning (mAP), résultats qualitatifs (cas réussis et erreurs courantes).
- Archive des images et des annotations. Au-delà de 512 Mo, lien de partage sans expiration (idem pour les poids si besoin).

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
