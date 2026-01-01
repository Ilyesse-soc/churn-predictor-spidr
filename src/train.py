"""
Script d'entraînement du modèle de prédiction de churn.
Charge les données, prétraite, entraîne un RandomForest et sauvegarde le modèle + métriques.
"""

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def load_and_prepare_data(data_path):
    """Charge et prépare les données pour l'entraînement."""
    df = pd.read_csv(data_path)
    
    # Normaliser la colonne Churn (Yes/No -> 1/0)
    if df['Churn'].dtype == 'object':
        df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})
    
    # Séparer features et target
    X = df.drop(columns=['Churn'])
    y = df['Churn']
    
    # Supprimer CustomerID si présent (identifiant non prédictif)
    if 'CustomerID' in X.columns:
        X = X.drop(columns=['CustomerID'])
    
    return X, y


def detect_feature_types(X):
    """Détecte automatiquement les features numériques et catégorielles."""
    numeric_features = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
    categorical_features = X.select_dtypes(include=['object', 'bool', 'category']).columns.tolist()
    
    return numeric_features, categorical_features


def build_pipeline(numeric_features, categorical_features):
    """Construit le pipeline de preprocessing + modèle."""
    # Preprocessing
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numeric_features),
            ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
        ])
    
    # Pipeline complet
    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('classifier', RandomForestClassifier(
            n_estimators=200,
            class_weight='balanced',
            random_state=42,
            n_jobs=-1
        ))
    ])
    
    return pipeline


def train_and_evaluate(X, y, pipeline):
    """Entraîne le modèle et calcule les métriques."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, 
        test_size=0.2, 
        stratify=y, 
        random_state=42
    )
    
    print("Entraînement du modèle...")
    pipeline.fit(X_train, y_train)
    
    print("\nÉvaluation sur le jeu de test...")
    y_pred = pipeline.predict(X_test)
    
    accuracy = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average='binary')
    
    print(f"\nAccuracy: {accuracy:.4f}")
    print(f"F1-Score: {f1:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    metrics = {
        'accuracy': float(accuracy),
        'f1_score': float(f1),
        'n_samples': len(X),
        'n_train': len(X_train),
        'n_test': len(X_test)
    }
    
    return pipeline, metrics


def save_model_and_metrics(pipeline, metrics, feature_cols, numeric_features, categorical_features, models_dir, metrics_path):
    """Sauvegarde le modèle et les métriques."""
    models_dir.mkdir(exist_ok=True)
    model_path = models_dir / 'model.joblib'
    
    joblib.dump(pipeline, model_path)
    print(f"\n✓ Modèle sauvegardé : {model_path}")
    
    # Enrichir les métriques avec les informations sur les features
    metrics['target_col'] = 'Churn'
    metrics['feature_cols'] = feature_cols
    metrics['numeric_features'] = numeric_features
    metrics['categorical_features'] = categorical_features
    
    with open(metrics_path, 'w', encoding='utf-8') as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    
    print(f"✓ Métriques sauvegardées : {metrics_path}")


def main():
    """Point d'entrée principal du script d'entraînement."""
    # Configuration des chemins
    BASE_DIR = Path(__file__).resolve().parents[1]
    DATA_PATH = BASE_DIR / 'data' / 'customer_churn.csv'
    MODELS_DIR = BASE_DIR / 'models'
    METRICS_PATH = BASE_DIR / 'metrics.json'
    
    print("=" * 60)
    print("ENTRAÎNEMENT DU MODÈLE DE PRÉDICTION DE CHURN")
    print("=" * 60)
    
    # Chargement des données
    print(f"\nChargement des données depuis : {DATA_PATH}")
    X, y = load_and_prepare_data(DATA_PATH)
    print(f"✓ Données chargées : {len(X)} lignes, {len(X.columns)} features")
    
    # Détection des types de features
    numeric_features, categorical_features = detect_feature_types(X)
    print(f"\n✓ Features numériques ({len(numeric_features)}): {numeric_features}")
    print(f"✓ Features catégorielles ({len(categorical_features)}): {categorical_features}")
    
    # Construction du pipeline
    pipeline = build_pipeline(numeric_features, categorical_features)
    
    # Entraînement et évaluation
    trained_pipeline, metrics = train_and_evaluate(X, y, pipeline)
    
    # Sauvegarde
    save_model_and_metrics(
        trained_pipeline, 
        metrics, 
        X.columns.tolist(),
        numeric_features,
        categorical_features,
        MODELS_DIR, 
        METRICS_PATH
    )
    
    print("\n" + "=" * 60)
    print("ENTRAÎNEMENT TERMINÉ AVEC SUCCÈS")
    print("=" * 60)


if __name__ == '__main__':
    main()
