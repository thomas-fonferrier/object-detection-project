# Jeu de données

Images de matchs NBA, détection d'objets (boîtes englobantes).

## Classes

Pas de classe « fond » : un objet absent = aucune boîte.

| Id | Classe |
|----|--------|
| 0 | joueur |
| 1 | parquet |
| 2 | gradins |
| 3 | panier |
| 4 | publicité |

## Contrat d'annotation

- Une image dans `raw/images/` a un fichier label de même radical dans le split correspondant.
- Exemple : `splits/train/images/0001.jpg` ↔ `splits/train/labels/0001.txt`.
- Format YOLO : une ligne par boîte, coordonnées normalisées dans `[0, 1]` :

```text
class_id x_center y_center width height
```

Exemple (deux joueurs et un panier) :

```text
0 0.42 0.55 0.08 0.22
0 0.61 0.53 0.07 0.20
3 0.88 0.35 0.10 0.28
```

- Les fichiers dans `annotations/` peuvent accueillir un export brut (COCO JSON, VOC XML, etc.) avant conversion vers les `.txt` YOLO des splits.
- Les couleurs du fichier `configs/nba_detection.yaml` servent seulement à l'affichage.

## Conseils d'annotation

- **joueur** : une boîte par joueur visible (corps entier si possible).
- **parquet** : une boîte englobant la zone de terrain visible.
- **gradins** : une ou plusieurs boîtes pour les tribunes.
- **panier** : planche + cercle + montant visible.
- **publicité** : une boîte par panneau / bandeau distinct.

## Volume (consigne du sujet)

- Au moins 150 images.
- Au moins 30 images où chaque classe apparaît (au moins une boîte).

## Répartition

Après annotation, placer chaque paire image / label dans un seul split :

- `splits/train/` — entraînement
- `splits/val/` — validation (choix du meilleur modèle et des hyperparamètres)
- `splits/test/` — test, utilisé seulement dans le notebook d'évaluation

Parts indicatives : 70 % / 15 % / 15 %.

## Archive de rendu

Archiver `raw/`, `annotations/` et `splits/` (images et labels). Si l'archive dépasse 512 Mo, la déposer sur un service de partage sans date d'expiration, comme indiqué dans le sujet.
