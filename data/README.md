# Jeu de données

Images de matchs NBA, segmentation sémantique.

## Contrat d'annotation

- Une image dans `raw/images/` a un masque de même radical dans `annotations/masks/`.
- Exemple : `raw/images/0001.jpg` ↔ `annotations/masks/0001.png`.
- Le masque est un PNG à un canal. La valeur de chaque pixel est l'identifiant de classe (0 à 5), pas une couleur.
- Les couleurs du fichier `configs/nba_segmentation.yaml` servent seulement à l'affichage.

| Id | Classe |
|----|--------|
| 0 | fond |
| 1 | joueur |
| 2 | parquet |
| 3 | gradins |
| 4 | panier |
| 5 | publicité |

## Volume (consigne du sujet)

- Au moins 150 images.
- Au moins 30 images où chaque classe d'intérêt (ids 1 à 5) est présente.

## Répartition

Après annotation, copier chaque paire image / masque dans un seul des trois dossiers :

- `splits/train/` — entraînement
- `splits/val/` — validation (choix du meilleur modèle et des hyperparamètres)
- `splits/test/` — test, utilisé seulement dans le notebook d'évaluation

Parts indicatives : 70 % / 15 % / 15 %. Chaque dossier de split contient `images/` et `masks/`.

## Archive de rendu

Archiver `raw/`, `annotations/` et `splits/` (images et masques). Si l'archive dépasse 512 Mo, la déposer sur un service de partage sans date d'expiration, comme indiqué dans le sujet.
