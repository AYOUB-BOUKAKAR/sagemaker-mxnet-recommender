# Documentation technique — Système de recommandation MXNet sur Amazon SageMaker

Mini-projet 4, module Cloud et Virtualisation (ENSAH, 2026-2027).
Version du dépôt : `v1.1`.

## 1. Objectif et périmètre

Recommander des films à un utilisateur à partir de son historique de notes, avec :
- un modèle entraîné avec **Apache MXNet (Gluon)** ;
- une **API** de recommandation et de prédiction de note ;
- un **déploiement réel sur Amazon SageMaker** (endpoint serverless), complété par une **simulation locale** du même service.

Choix structurant, conforme à l'énoncé : l'entraînement est fait **en local** (CPU, Docker) et SageMaker sert **uniquement au déploiement**, pour maîtriser les coûts.

## 2. Architecture globale

```mermaid
flowchart LR
    subgraph LOCAL["Poste de développement (Docker, MXNet 1.9.1)"]
        RAW["MovieLens 100K<br/>u.data, u.item"] --> PREP["data.py<br/>split chronologique 80/10/10"]
        PREP --> EDA["01_eda.ipynb<br/>rapport EDA"]
        PREP --> TRAIN["train.py (MF)<br/>train_bpr.py (BPR)"]
        TRAIN --> EVAL["evaluate.py<br/>02_evaluation.ipynb"]
        TRAIN --> ART["models/<br/>mf, bpr, seen.csv, items.csv"]
        ART --> TAR["model.tar.gz"]
        CODE["api/ + src/<br/>Dockerfile.serve"] --> IMG["image reco-serve"]
        IMG --> SIM["simulate_sagemaker.py<br/>simulation locale"]
        TAR --> SIM
    end

    subgraph AWS["AWS — région eu-north-1"]
        S3[("S3<br/>model/model.tar.gz")]
        ECR[("ECR<br/>reco-serve:latest")]
        ROLE["IAM<br/>reco-sagemaker-role"]
        MODEL["SageMaker Model<br/>reco-model"]
        CFG["Endpoint Config<br/>serverless 2048 Mo"]
        EP["Endpoint<br/>reco-endpoint"]
        CW["CloudWatch<br/>logs + métriques"]
        S3 --> MODEL
        ECR --> MODEL
        ROLE --> MODEL
        MODEL --> CFG --> EP --> CW
    end

    TAR -- "aws s3 cp" --> S3
    IMG -- "docker push" --> ECR
    CLIENT["Client<br/>AWS CLI / SDK"] -- "invoke-endpoint (SigV4)" --> EP
```

Le même artefact (`model.tar.gz`) et la même image (`reco-serve`) sont utilisés en simulation locale et sur AWS : ce qui a été validé en local est exactement ce qui tourne en production.

## 3. Structure du dépôt

```
src/reco/
  data.py         préparation et découpage des données
  baselines.py    références : moyenne globale, moyenne par film, popularité, aléatoire
  metrics.py      RMSE, MAE, P@k, R@k, NDCG@k, Hit@k
  model.py        modèle MF (HybridBlock Gluon) + score_matrix
  train.py        entraînement MF (perte L2, prédiction de note)
  train_bpr.py    entraînement BPR (perte de classement)
  evaluate.py     évaluation finale sur le test -> reports/metrics_test.json
  export.py       exporte seen.csv et items.csv pour l'API
api/
  app.py          API FastAPI (contrat SageMaker)
  serve.py        point d'entrée du conteneur (argument "serve", port 8080)
aws/
  simulate_sagemaker.py   simulation locale du service SageMaker
  trust.json, policy.json, endpoint-variants.json, payload*.json
  README.md       procédure de déploiement exécutée + journal
notebooks/        01_eda.ipynb, 02_evaluation.ipynb
reports/          rapports HTML/PDF, figures, metrics_test.json, simulation.json
docs/             DATASET.md, ARCHITECTURE.md
Dockerfile        image de développement (code monté en volume)
Dockerfile.serve  image de service (SageMaker et simulation)
```

Non versionnés (`.gitignore`) : `data/raw/`, `data/processed/`, `models/`, `model.tar.gz`. Le modèle entraîné est livré en pièce jointe de la Release GitHub `v1.1`.

## 4. Données

| Élément | Valeur |
|---|---|
| Source | MovieLens 100K (GroupLens) |
| Volume | 100 000 notes (1 à 5), 943 utilisateurs, 1 682 films |
| Identifiants | convertis en index à partir de 0 |
| Découpage | chronologique **par utilisateur** : 80 % train / 10 % val / 10 % test |
| Tailles | train 80 024, val 9 988, test 9 988 |
| Démarrage à froid | 32 films de val et 45 films de test absents du train |

Le découpage chronologique évite la fuite de données : le modèle apprend sur le passé de chaque utilisateur et il est évalué sur son futur. Le détail est dans `docs/DATASET.md` et l'analyse exploratoire dans `reports/eda_report.html`.

## 5. Modèles

Les deux modèles partagent la même classe `MF` (`src/reco/model.py`), un `HybridBlock` Gluon :

    score(u, i) = μ + b_u + b_i + p_u · q_i

- `p_u`, `q_i` : embeddings de dimension k (couches `Embedding`) ;
- `b_u`, `b_i` : biais utilisateur et film ; `μ` : moyenne globale du train.

| | MF (note) | BPR (classement) |
|---|---|---|
| Objectif | prédire la note | placer un film aimé au-dessus d'un film non vu |
| Données | toutes les notes du train | positifs = note ≥ 4, négatifs tirés au hasard à chaque époque |
| Perte | L2 (erreur quadratique) | −log σ(score(u, i⁺) − score(u, i⁻)) |
| Hyperparamètres retenus | k = 32, wd = 1e-4, biais sans weight decay, Adam lr 0,005 | k = 32, wd = 1e-5, Adam lr 0,005 |
| Arrêt anticipé | RMSE de validation (patience 5) | NDCG@10 de validation (patience 8) |
| Fichiers | `models/mf.params`, `mf.json` | `models/bpr.params`, `bpr.json` |

Détail technique : l'optimiseur Adam applique le weight decay sur tous les paramètres. Les biais ont donc `wd_mult = 0` (`--bias_wd 0`), sinon ils sont écrasés vers zéro.

## 6. Évaluation

Protocole : sélection des hyperparamètres sur **val**, chiffres finaux sur **test** uniquement. En classement, un film est « pertinent » si sa note est ≥ 4. Les films déjà vus (train + val) sont exclus du top 10.

| Prédiction de note (test) | RMSE | MAE |
|---|---|---|
| Moyenne par film | 1,0829 | — |
| **MF** | **0,9906** (−8,5 %) | — |

| Recommandation (test) | NDCG@10 | Hit@10 |
|---|---|---|
| Popularité | 0,0743 | 0,3190 |
| **BPR** | **0,1010** (+36 %) | **0,3798** |

Les valeurs complètes sont dans `reports/metrics_test.json` et l'analyse dans `reports/evaluation_report.html`.

Constat clé : le modèle MF, optimisé pour la note, classe **moins bien** que la popularité (en validation). D'où la répartition des rôles dans l'API : **BPR pour recommander, MF pour prédire une note**.

## 7. API

FastAPI, `api/app.py`. Au démarrage, l'API charge les deux modèles depuis `MODEL_DIR` (`/opt/ml/model` par défaut) et précalcule les matrices de scores (943 × 1 682), donc chaque requête se résume à un tri.

| Route | Rôle |
|---|---|
| `GET /ping` | santé (exigée par SageMaker) |
| `POST /invocations` | point d'entrée SageMaker, tâche `recommend` ou `predict` |
| `GET /recommend/{user}?k=10` | raccourci de lecture (local) |
| `GET /docs` | documentation Swagger |

Exemples de requêtes (`aws/payload*.json`) :

```json
{"task": "recommend", "user": 3, "k": 5}
{"task": "predict", "user": 3, "item": 49}
{"task": "recommend", "user": 99999, "k": 5}
```

Règles métier :
- utilisateur connu → top k BPR, sans les films déjà vus (`mode: personnalise`) ;
- utilisateur inconnu → films les plus populaires (`mode: popularite (cold start)`) ;
- prédiction pour un utilisateur ou un film inconnu → moyenne globale (`mode: moyenne globale (cold start)`) ;
- notes MF bornées entre 1 et 5 ; tâche invalide → HTTP 400.

## 8. Conteneurisation

`Dockerfile.serve` : `python:3.8-slim`, MXNet 1.9.1, numpy 1.23.5, pandas 1.5.3, FastAPI, Uvicorn. Le code (`src/`, `api/`) est copié dans l'image, le modèle n'y est **pas** : il est fourni à l'exécution dans `/opt/ml/model`.

Contrat SageMaker « bring your own container » respecté :
- le conteneur est lancé avec l'argument `serve` (`ENTRYPOINT ["python","-m","api.serve"]`, `CMD ["serve"]`) ;
- écoute sur le port 8080 ;
- `GET /ping` et `POST /invocations` ;
- SageMaker extrait `model.tar.gz` dans `/opt/ml/model`.

Pourquoi un conteneur personnalisé : MXNet est archivé par Apache, sa dernière version (1.9.1) n'est installable proprement qu'avec Python 3.8. La figer dans une image garantit le même environnement en local et sur AWS.

## 9. Déploiement sur Amazon SageMaker

| Ressource | Nom | Rôle |
|---|---|---|
| S3 | `reco-mxnet-<compte>` / `model/model.tar.gz` | artefact du modèle |
| ECR | `reco-serve:latest` | image du service |
| IAM (rôle) | `reco-sagemaker-role` | lecture S3 et ECR, écriture des logs, rien d'autre |
| IAM (utilisateur) | `reco-deploy` | utilisé par la CLI, limité aux ressources `reco-*` |
| SageMaker Model | `reco-model` | image + artefact + rôle |
| Endpoint Config | `reco-cfg` | serverless, 2 048 Mo, concurrence max 2 |
| Endpoint | `reco-endpoint` | point d'appel, statut `InService` |
| CloudWatch | `/aws/sagemaker/Endpoints/reco-endpoint` | journaux et métriques |

```mermaid
sequenceDiagram
    participant C as Client (AWS CLI)
    participant E as Endpoint SageMaker
    participant K as Conteneur reco-serve
    C->>E: invoke-endpoint (JSON, signé SigV4)
    alt endpoint au repos
        E->>K: démarrage du conteneur + chargement du modèle (~5,5 s)
    end
    E->>K: POST /invocations
    K-->>E: JSON (recommandations ou note)
    E-->>C: réponse
    K--)E: logs -> CloudWatch
```

Choix du **serverless** : aucun coût au repos, facturation à l'appel, adapté à une démonstration. La contrepartie est le démarrage à froid.

Mesures (2 décembre 2026, depuis le Maroc via l'AWS CLI) :
- premier appel après inactivité : **6 480 ms** ;
- appels à chaud : **805 à 940 ms**, médiane ≈ 837 ms, dont l'essentiel est le démarrage de la CLI et le réseau ;
- latence propre au modèle : métrique CloudWatch `ModelLatency` ; démarrage à froid : `ModelSetupTime`.

Les réponses de l'endpoint sont identiques à celles de l'API locale. Procédure complète, commandes et incidents rencontrés : `aws/README.md`.

## 10. Simulation locale du service

`aws/simulate_sagemaker.py` reproduit le cycle SageMaker sans AWS : extraction de `model.tar.gz` dans un dossier monté en `/opt/ml/model`, lancement de l'image `reco-serve` avec `serve`, attente de `/ping`, puis 200 requêtes sur `/invocations`.

Résultat (`reports/simulation.json`) : 200 requêtes, 0 erreur, p50 3,5 ms, p95 18 ms, p99 24,3 ms. Cette latence est mesurée sur la même machine, sans réseau : elle n'est pas comparable à la latence mesurée depuis le Maroc vers Stockholm.

## 11. Sécurité et coûts

- Aucune clé ni identifiant de compte dans le dépôt ; accès CLI par le profil local `reco`.
- Principe du moindre privilège : utilisateur `reco-deploy` et rôle `reco-sagemaker-role` limités aux ressources du projet ; `iam:PassRole` restreint au service SageMaker.
- Coût : endpoint serverless (rien au repos), stockage ECR et S3 de l'ordre de quelques centimes par mois.
- Après la soutenance : suppression de toutes les ressources (`aws/README.md`, section 6), puis de la clé, de l'utilisateur et de sa politique.

## 12. Reproduire le projet

Entraînement et évaluation, dans le conteneur de développement (`Dockerfile`) :

```bash
python -m reco.data
python -m reco.baselines val
python -m reco.train --k 32 --wd 1e-4 --bias_wd 0 --out models/mf
python -m reco.train_bpr --k 32 --wd 1e-5 --out models/bpr
python -m reco.evaluate
python -m reco.export
```

Empaquetage et service local (PowerShell) :

```powershell
tar -czf model.tar.gz -C models mf.params mf.json bpr.params bpr.json seen.csv items.csv
docker build --provenance=false -f Dockerfile.serve -t reco-serve .
python aws\simulate_sagemaker.py
docker run --rm -p 8080:8080 -v "${PWD}\models:/opt/ml/model" reco-serve
```

Déploiement AWS : `aws/README.md`, sections 0 à 5.

## 13. Limites et pistes d'amélioration

- **MXNet archivé** : version figée 1.9.1 ; une migration vers PyTorch garderait la même architecture (mêmes embeddings, même API, même contrat SageMaker).
- **Démarrage à froid** du serverless (≈ 6,5 s) : un endpoint provisionné ou un appel de maintien en chaleur le supprimerait, au prix d'un coût fixe.
- **Données** : MovieLens 100K est petit et ancien ; les nouveaux films sans historique ne sont pas recommandables par BPR (seulement via la popularité).
- **Modèle** : pas de caractéristiques de contenu (genres, dates) ; un modèle hybride aiderait le démarrage à froid côté films.
- **Exposition** : l'endpoint exige une signature IAM ; une ouverture au web passerait par API Gateway et Lambda.
- **MLOps** : entraînement manuel ; un pipeline (SageMaker Pipelines ou CI) automatiserait réentraînement, évaluation et redéploiement.

## 14. Correspondance avec les livrables

| Livrable demandé | Emplacement |
|---|---|
| Jeu de données préparé et documenté | `src/reco/data.py`, `docs/DATASET.md` |
| Rapport d'analyse exploratoire | `notebooks/01_eda.ipynb`, `reports/eda_report.html` |
| Code source | `src/reco/`, `api/` |
| Modèle entraîné et sauvegardé | Release GitHub `v1.1` (`model.tar.gz`) |
| Rapport d'évaluation | `notebooks/02_evaluation.ipynb`, `reports/evaluation_report.html`, `reports/metrics_test.json` |
| API de recommandation | `api/app.py` (Swagger : `/docs`) |
| Démonstration de déploiement | endpoint `reco-endpoint` (vidéo), `aws/README.md`, `aws/simulate_sagemaker.py` |
| Documentation technique et architecture | ce document |
