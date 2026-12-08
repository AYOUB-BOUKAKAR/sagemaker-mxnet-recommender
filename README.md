# Système de recommandation avec Apache MXNet sur Amazon SageMaker

Mini-projet n° 4 du module **Cloud et Virtualisation** — ENSAH, Génie Informatique 3 (Génie Logiciel), 2026-2027.
Réalisé par **Ayoub BOUKAKAR** et **Mohamed BENZRAIDI**, encadré par **Pr. H. ROUTAIB**.

Recommandation de films à partir de l'historique de notes (MovieLens 100K) : modèles entraînés avec **Apache MXNet (Gluon)**, servis par une **API FastAPI** dans un conteneur Docker, et **déployés sur un endpoint serverless Amazon SageMaker** (région `eu-north-1`).

## Résultats clés

| Indicateur (jeu de test) | Référence | Modèle | Gain |
|---|---|---|---|
| RMSE (prédiction de note) | 1,0829 (moyenne par film) | 0,9906 (MF) | −8,5 % |
| NDCG@10 (classement) | 0,0743 (popularité) | 0,1010 (BPR) | +36 % |
| Hit@10 | 0,3190 (popularité) | 0,3798 (BPR) | |

| Service | Mesure |
|---|---|
| Simulation locale (200 requêtes) | 0 erreur, p50 3,5 ms, p95 18 ms |
| Endpoint SageMaker, `ModelLatency` | 1,7 ms |
| Démarrage à froid (`ModelSetupTime`) | 5,3 s |
| Coût au repos | nul (serverless) |

## Architecture

```
Poste local (Docker, Python 3.8, MXNet 1.9.1)            AWS eu-north-1
  MovieLens 100K -> data.py -> train.py / train_bpr.py
  models/ -> model.tar.gz  ------------------------->  S3  (model/model.tar.gz)
  api/ + Dockerfile.serve -> image reco-serve  ------>  ECR (reco-serve:latest)
  simulate_sagemaker.py (simulation locale)            SageMaker Model + rôle IAM
                                                        -> Endpoint Config serverless (2 048 Mo)
                                                        -> Endpoint reco-endpoint -> CloudWatch
```

Détails et schémas : [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md). Procédure de déploiement : [`aws/README.md`](aws/README.md).

## Outils

Python 3.8, NumPy, Pandas, Apache MXNet 1.9.1 (Gluon), Jupyter, Matplotlib, Seaborn, FastAPI, Uvicorn, Docker, Git et GitHub ; AWS : S3, ECR, IAM, SageMaker, CloudWatch, AWS CLI.

## Structure du dépôt

| Dossier | Contenu |
|---|---|
| `src/reco/` | Préparation des données, références, modèle MF (Gluon), entraînement MF et BPR, métriques, évaluation, export |
| `notebooks/` | `01_eda.ipynb` (analyse exploratoire), `02_evaluation.ipynb` (évaluation) |
| `reports/` | Rapports HTML et PDF, figures, `metrics_test.json`, `simulation.json` |
| `api/` | API FastAPI (`app.py`) et point d'entrée SageMaker (`serve.py`) |
| `aws/` | Simulation locale, politiques IAM, configuration de l'endpoint, requêtes de test, procédure de déploiement |
| `docs/` | `DATASET.md`, `ARCHITECTURE.md` |
| `Dockerfile` / `Dockerfile.serve` | Image de développement / image de service `reco-serve` |

## Reproduire (PowerShell, Docker Desktop)

```powershell
# 1. Environnement de développement (MXNet exige Python 3.8)
docker build -t reco-mxnet .
docker run --rm -it -v "${PWD}:/app" reco-mxnet bash

# 2. Dans le conteneur : données, entraînement, évaluation, export
python -m reco.data
python -m reco.baselines val
python -m reco.train --k 32 --wd 1e-4 --bias_wd 0 --out models/mf
python -m reco.train_bpr --k 32 --wd 1e-5 --out models/bpr
python -m reco.evaluate
python -m reco.export
exit

# 3. Archive du modèle et image de service
tar -czf model.tar.gz -C models mf.params mf.json bpr.params bpr.json seen.csv items.csv
docker build --provenance=false -f Dockerfile.serve -t reco-serve .

# 4. Simulation locale du service SageMaker
python aws\simulate_sagemaker.py

# 5. API en local, documentation sur http://localhost:8080/docs
docker run --rm -p 8080:8080 -v "${PWD}\models:/opt/ml/model" reco-serve
```

Notebooks : `docker run --rm -it -v "${PWD}:/app" -p 8888:8888 reco-mxnet jupyter lab --ip=0.0.0.0 --no-browser --allow-root`

## API

| Route | Rôle |
|---|---|
| `GET /ping` | Contrôle de santé exigé par SageMaker |
| `POST /invocations` | `{"task": "recommend", "user": 3, "k": 5}` ou `{"task": "predict", "user": 3, "item": 49}` |
| `GET /recommend/{user}?k=10` | Recommandations directes (usage local) |
| `GET /docs` | Documentation Swagger |

Utilisateur connu : classement BPR sans les films déjà vus. Utilisateur inconnu : films les plus populaires. Prédiction impossible : moyenne globale. Requête invalide : HTTP 400.

## Versions

`v0.5-api`, `v0.6-evaluation`, `v1.0` (déploiement AWS), `v1.1` (mesures et procédure de déploiement).
