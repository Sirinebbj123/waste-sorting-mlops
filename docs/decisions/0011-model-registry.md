# 0011 · Model Registry MLflow : champion, challenger, precedent

- Date : 2026-11-27
- Statut : accepté
- Autrices : Syrine et Maryem

## Contexte

Les entraînements sont tracés dans MLflow (DagsHub) et les poids sont versionnés par DVC.
Mais rien ne disait **quel** modèle est en service, ni comment en changer : le modèle
déployé était simplement le dernier `dvc repro`. Impossible de comparer proprement un
nouveau modèle à celui en production, ou de revenir en arrière sans toucher à Git.

## Décision

- Deux modèles enregistrés dans le **Model Registry MLflow** de DagsHub :
  `ecotri-classifieur` (ResNet18, comparé sur `val_f1_macro`) et `ecotri-detecteur`
  (YOLOv8n, comparé sur `val_mAP50`). Chaque run d'entraînement devient une **version**
  liée à son run (paramètres, métriques, commit Git, empreinte DVC des données).
- Les rôles sont des **alias** (les « stages » Staging/Production sont dépréciés depuis MLflow 2.9) :
  - `champion` : le modèle en service ;
  - `challenger` : le dernier modèle enregistré, candidat ;
  - `precedent` : l'ancien champion, pour un retour arrière en une commande.
  Si le serveur ne connaît pas les alias, le script se replie sur les stages
  (Production / Staging / Archived).
- **Règle de promotion** (`waste_core/promotion.py`, testée) : le challenger devient champion
  seulement s'il fait **strictement mieux** que champion + marge (`ml/configs/registre.yaml`).
- Un seul script, `ml/src/registry/registre.py` : `enregistrer`, `comparer`, `promouvoir`,
  `retour-arriere`, `telecharger`, `lister`.
- **Le CD déploie le champion** : à chaque tag `v*`, il télécharge les poids de la version
  `champion` à la place de ceux de DVC, puis construit l'image. `/info` affiche la version
  du registre en service (`ml/reports/registre.json`).

## Conséquences

- On sait à tout moment quel modèle tourne et d'où il vient (run → commit → données).
- Promouvoir ou revenir en arrière ne demande ni réentraînement ni commit : un alias change,
  puis un tag relance le CD.
- Le flow d'entraînement continu (Prefect) s'appuie sur ces alias pour décider seul
  d'une promotion.
- Limite : la comparaison se fait sur le jeu de **validation** ; quand l'évaluation sur le test
  gelé (`feat/eval-test`) est fusionnée, on peut comparer aussi sur ce test.
