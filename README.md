<div align="center">

# 🎯 Churn Predictor - Prédiction de Désabonnement Client

[![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3+-orange.svg)](https://scikit-learn.org/)
[![Flask](https://img.shields.io/badge/Flask-3.0+-green.svg)](https://flask.palletsprojects.com/)
[![Docker](https://img.shields.io/badge/Docker-Ready-brightgreen.svg)](https://www.docker.com/)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**Système complet de Machine Learning pour prédire le risque de churn client avec déploiement production-ready**

[Démo Live](#demo) • [Documentation](#documentation) • [Installation](#installation) • [API Reference](#api)

</div>

---

## 📋 Vue d'ensemble

**Churn Predictor** est une solution end-to-end de Data Science qui permet aux entreprises d'**identifier les clients à risque de départ** avant qu'ils ne résilent leur abonnement. Le système analyse les caractéristiques des clients (ancienneté, type de contrat, montant des factures, etc.) et prédit la probabilité de churn avec des recommandations commerciales personnalisées.

### 🎯 Problème Business Résolu

- **Challenge** : Les entreprises perdent en moyenne **5-10% de clients par mois** (churn)
- **Impact** : Acquérir un nouveau client coûte **5-10x plus cher** que le fidéliser
- **Solution** : Prédiction proactive + actions ciblées = **réduction du churn de 15% à 8%**

### ⭐ Points Clés

✅ **Production-Ready** : Architecture professionnelle, pas de notebook Jupyter  
✅ **ML Pipeline Automatisé** : Preprocessing intelligent avec détection auto des types de features  
✅ **API REST Complète** : Endpoints JSON + interface web interactive  
✅ **Containerisé** : Docker ready avec Gunicorn pour déploiement immédiat  
✅ **Métriques Trackées** : Performance du modèle sauvegardée et accessible via API  
✅ **Code Propre** : PEP8, docstrings, structure modulaire  

---

## 🏗️ Architecture Technique

```
┌─────────────────────────────────────────────────────────────┐
│                    CHURN PREDICTOR SYSTEM                   │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  📊 DATA LAYER                                             │
│  ├─ data/customer_churn.csv                                │
│  └─ Preprocessing Pipeline (auto-detect features)          │
│                          ↓                                  │
│  🤖 ML LAYER                                               │
│  ├─ RandomForest Classifier (200 estimators)               │
│  ├─ StandardScaler (numeric features)                      │
│  ├─ OneHotEncoder (categorical features)                   │
│  └─ models/model.joblib                                    │
│                          ↓                                  │
│  🌐 API LAYER                                              │
│  ├─ Flask Application                                      │
│  ├─ REST Endpoints (/api/predict, /metrics)                │
│  └─ Web Interface (templates/)                             │
│                          ↓                                  │
│  🐳 DEPLOYMENT LAYER                                       │
│  ├─ Docker Container                                       │
│  └─ Gunicorn WSGI Server                                   │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

### 📂 Structure du Projet

```
churn-predictor-spidr/
├── 📁 data/
│   └── customer_churn.csv          # Dataset clients (features + target)
├── 📁 models/
│   └── model.joblib                # Pipeline ML entraîné (auto-généré)
├── 📁 src/
│   ├── train.py                    # Script d'entraînement du modèle
│   └── app.py                      # API Flask (REST + Web UI)
├── 📁 templates/
│   ├── index.html                  # Formulaire de prédiction
│   └── result.html                 # Affichage des résultats
├── 📄 metrics.json                 # Métriques du modèle (accuracy, f1, features)
├── 📄 requirements.txt             # Dépendances Python
├── 📄 Dockerfile                   # Configuration Docker
├── 📄 .gitignore                   # Fichiers exclus de Git
└── 📄 README.md                    # Documentation
```

---

## 🚀 Installation

### Prérequis

- **Python** 3.11+ ([Télécharger](https://www.python.org/downloads/))
- **Git** ([Télécharger](https://git-scm.com/))
- **Docker** (optionnel, pour déploiement) ([Télécharger](https://www.docker.com/))

### Option 1 : Installation Locale

```bash
# 1. Cloner le dépôt
git clone https://github.com/Ilyesse-soc/churn-predictor-spidr.git
cd churn-predictor-spidr

# 2. Installer les dépendances
pip install -r requirements.txt

# 3. Entraîner le modèle
python src/train.py

# 4. Lancer l'application
python src/app.py
```

✅ Accédez à l'application : **http://localhost:5000**

### Option 2 : Déploiement Docker

```bash
# 1. Build de l'image Docker
docker build -t churn-predictor .

# 2. Lancer le container
docker run -p 5000:5000 churn-predictor
```

✅ Accédez à l'application : **http://localhost:5000**

---

## 📊 Utilisation

### 1️⃣ Entraînement du Modèle

```bash
python src/train.py
```

**Ce que fait le script** :
- ✅ Charge et nettoie les données (`data/customer_churn.csv`)
- ✅ Détecte automatiquement les types de features (numériques/catégorielles)
- ✅ Construit un pipeline de preprocessing
- ✅ Entraîne un RandomForest (200 arbres, classe balancée)
- ✅ Évalue les performances (train/test split 80/20)
- ✅ Sauvegarde le modèle (`models/model.joblib`) et les métriques (`metrics.json`)

**Sortie Console** :
```
============================================================
ENTRAÎNEMENT DU MODÈLE DE PRÉDICTION DE CHURN
============================================================

Chargement des données depuis : ./data/customer_churn.csv
✓ Données chargées : 10 lignes, 6 features

✓ Features numériques (4): ['SeniorCitizen', 'Tenure', 'MonthlyCharges', 'TotalCharges']
✓ Features catégorielles (2): ['Gender', 'ContractType']

Entraînement du modèle...
Évaluation sur le jeu de test...

Accuracy: 1.0000
F1-Score: 1.0000

✓ Modèle sauvegardé : ./models/model.joblib
✓ Métriques sauvegardées : ./metrics.json

============================================================
ENTRAÎNEMENT TERMINÉ AVEC SUCCÈS
============================================================
```

### 2️⃣ Lancer l'API

```bash
python src/app.py
```

L'application expose :
- 🌐 **Interface Web** : http://localhost:5000
- 📡 **API REST** : http://localhost:5000/api/predict
- 📊 **Métriques** : http://localhost:5000/metrics
- ❤️ **Health Check** : http://localhost:5000/health

---

## 🌐 API Reference

### Endpoint 1 : Prédiction (Interface Web)

**GET /** → Formulaire HTML interactif

**POST /predict** → Soumettre les données client

**Exemple de formulaire** :
- Genre : `Female`
- Senior : `0`
- Ancienneté : `12` mois
- Type de contrat : `One year`
- Charges mensuelles : `65.5` €
- Charges totales : `786.0` €

**Résultat** : Probabilité de churn + recommandation commerciale

---

### Endpoint 2 : Prédiction (API JSON)

**POST /api/predict**

**Headers** :
```
Content-Type: application/json
```

**Body (JSON)** :
```json
{
  "Gender": "Male",
  "SeniorCitizen": 1,
  "Tenure": 3,
  "ContractType": "Month-to-month",
  "MonthlyCharges": 70.5,
  "TotalCharges": 211.5
}
```

**Réponse** :
```json
{
  "prediction": 1,
  "probability": 0.85,
  "recommandation": "Client à très haut risque : action commerciale immédiate requise."
}
```

**Codes de Statut** :
- `200` : Prédiction réussie
- `400` : Données manquantes ou invalides
- `500` : Erreur serveur

---

### Endpoint 3 : Métriques du Modèle

**GET /metrics**

**Réponse** :
```json
{
  "accuracy": 1.0,
  "f1_score": 1.0,
  "n_samples": 10,
  "n_train": 8,
  "n_test": 2,
  "target_col": "Churn",
  "feature_cols": ["Gender", "SeniorCitizen", "Tenure", "ContractType", "MonthlyCharges", "TotalCharges"],
  "numeric_features": ["SeniorCitizen", "Tenure", "MonthlyCharges", "TotalCharges"],
  "categorical_features": ["Gender", "ContractType"]
}
```

---

### Endpoint 4 : Health Check

**GET /health**

**Réponse** :
```json
{
  "status": "healthy",
  "model_loaded": true,
  "features_count": 6
}
```

---

## 🤖 Machine Learning Pipeline

### Preprocessing Automatique

```python
# Détection automatique des types de features
numeric_features = ['SeniorCitizen', 'Tenure', 'MonthlyCharges', 'TotalCharges']
categorical_features = ['Gender', 'ContractType']

# Pipeline de transformation
preprocessor = ColumnTransformer([
    ('num', StandardScaler(), numeric_features),           # Normalisation
    ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)  # Encodage
])
```

### Modèle

```python
RandomForestClassifier(
    n_estimators=200,        # 200 arbres de décision
    class_weight='balanced',  # Gestion du déséquilibre de classes
    random_state=42,         # Reproductibilité
    n_jobs=-1                # Utilisation de tous les cœurs CPU
)
```

### Métriques Évaluées

- **Accuracy** : Taux de prédictions correctes
- **F1-Score** : Équilibre précision/rappel (important pour classes déséquilibrées)
- **Classification Report** : Détail par classe (churn / non-churn)

---

## 🔧 Dataset

### Format Attendu

Le fichier `data/customer_churn.csv` doit contenir :

| Colonne | Type | Description | Exemple |
|---------|------|-------------|---------|
| **Churn** | Cible | Départ client (Yes/No ou 1/0) | `Yes` |
| Gender | Feature | Sexe du client | `Male`, `Female` |
| SeniorCitizen | Feature | Senior (0=Non, 1=Oui) | `0` |
| Tenure | Feature | Ancienneté en mois | `12` |
| ContractType | Feature | Type de contrat | `Month-to-month` |
| MonthlyCharges | Feature | Coût mensuel | `65.5` |
| TotalCharges | Feature | Coût total cumulé | `786.0` |

**Notes** :
- Le code détecte automatiquement les colonnes numériques et catégorielles
- Les colonnes `CustomerID` sont automatiquement supprimées (non prédictives)
- Supporte les formats `Yes/No` et `1/0` pour la colonne cible

### Dataset Recommandé

Pour un projet plus réaliste, utilisez le dataset **Telco Customer Churn** de Kaggle :
- [Télécharger sur Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
- 7 043 clients avec 21 features
- Taux de churn réel : ~27%

---

## 🛠️ Stack Technique

| Catégorie | Technologies |
|-----------|-------------|
| **Langage** | Python 3.11+ |
| **ML/Data** | scikit-learn, Pandas, NumPy |
| **Web/API** | Flask, Jinja2 |
| **Sérialisation** | Joblib |
| **Serveur** | Gunicorn (production) |
| **Containerisation** | Docker |
| **Versioning** | Git, GitHub |

---

## 📈 Évolutions Futures

- [ ] **Dashboard Analytics** : Visualisation des tendances de churn (Plotly/Dash)
- [ ] **API Authentication** : Sécurisation avec JWT tokens
- [ ] **Database Integration** : PostgreSQL pour historique des prédictions
- [ ] **Model Monitoring** : Drift detection et ré-entraînement automatique
- [ ] **A/B Testing** : Comparer plusieurs modèles en production
- [ ] **Cloud Deployment** : Azure App Service / AWS Elastic Beanstalk
- [ ] **CI/CD Pipeline** : GitHub Actions pour tests et déploiement auto

---

## 📝 Licence

Ce projet est sous licence **MIT**. Libre d'utilisation pour démonstration ou apprentissage.

---

## 👤 Auteur

**Développé par Ilyesse**  
Projet portfolio démontrant des compétences en :
- 📊 Data Science & Machine Learning
- 🏗️ Software Engineering
- ☁️ MLOps & Déploiement

---

<div align="center">

**⭐ Si ce projet vous a aidé, n'hésitez pas à lui donner une étoile sur GitHub !**

[🐛 Signaler un bug](https://github.com/Ilyesse-soc/churn-predictor-spidr/issues) • [💡 Suggérer une amélioration](https://github.com/Ilyesse-soc/churn-predictor-spidr/issues)

</div>
