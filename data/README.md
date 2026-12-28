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

- **joueur** : une boîte par joueur présent sur le terrain (corps entier si possible). Ne pas annoter les arbitres, les joueurs sur le banc, les entraîneurs ni le public.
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

La répartition se fait par vidéo entière, pour qu'aucune vidéo ne soit dans deux splits :

```powershell
python scripts/make_splits.py data/annotations/export_final_corrige.zip --images data/annotations/lot_210/images
```

| Split | Vidéos | Images | joueur | parquet | gradins | panier | publicité |
|-------|--------|--------|--------|---------|---------|--------|-----------|
| train | 10 | 138 | 1129 | 138 | 239 | 120 | 292 |
| val | 2 | 29 | 256 | 29 | 51 | 26 | 60 |
| test | 2 | 30 | 251 | 30 | 53 | 26 | 63 |
| total | 14 | 197 | 1636 | 197 | 343 | 172 | 415 |

Les cinq dernières colonnes comptent des boîtes. 13 images du lot de 210 ont été écartées (`annotations/lot_210/images_ecartees.txt`).

## Archive de rendu

Archiver `raw/`, `annotations/` et `splits/` (images et labels). Si l'archive dépasse 512 Mo, la déposer sur un service de partage sans date d'expiration, comme indiqué dans le sujet.
