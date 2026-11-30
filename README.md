# Segmentation sémantique — images de matchs NBA

Projet SISE, Deep Learning for Computer Vision 2026/2027.

Segmenter pixel à pixel des images de match : joueurs, parquet, gradins, panier et panneaux publicitaires. L'architecture est un CNN existant, adapté par finetuning sur ce jeu.

## Classes

| Id | Nom | Rôle |
|----|-----|------|
| 0 | fond | pixels hors des cinq classes |
| 1 | joueur | joueurs sur le terrain |
| 2 | parquet | surface du terrain |
| 3 | gradins | tribunes et spectateurs |
| 4 | panier | cercle, planche et structure du panier |
| 5 | publicité | panneaux et affichages publicitaires |

Les couleurs d'affichage et les chemins sont dans `configs/nba_segmentation.yaml`.

## Arborescence

```
.
├── Project_SISE_2026_2027.pdf   # sujet
├── README.md
├── requirements.txt
├── configs/
│   └── nba_segmentation.yaml    # classes, splits, hyperparamètres
├── data/
│   ├── raw/images/              # images originales
│   ├── annotations/masks/       # masques (id de classe par pixel)
│   └── splits/
│       ├── train/{images,masks}
│       ├── val/{images,masks}
│       └── test/{images,masks}
├── notebooks/
│   ├── 01_entrainement.ipynb    # finetuning sur train, suivi sur val
│   └── 02_evaluation.ipynb      # meilleur modèle sur le test
├── src/                         # chargement, modèle, métriques, figures
├── scripts/                     # préparation des splits, export de l'archive
├── models/checkpoints/          # poids du meilleur modèle
├── outputs/
│   ├── figures/qualitatif/      # réussites et erreurs pour le rapport
│   ├── metrics/                 # mIoU, Dice, accuracy
│   └── logs/
└── report/                      # rapport PDF, 10 pages maximum
```

## Livrables du sujet

- `notebooks/01_entrainement.ipynb` : entraînement ou adaptation du modèle.
- `notebooks/02_evaluation.ipynb` : évaluation du meilleur modèle sur le jeu de test.
- `report/` : rapport PDF (10 pages maximum) — architecture, hyperparamètres et leurs justifications, résultats quantitatifs du finetuning, résultats qualitatifs (cas réussis et erreurs courantes).
- Archive des images et des annotations. Au-delà de 512 Mo, lien de partage sans expiration (idem pour les poids si besoin).

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
