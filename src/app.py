"""
API Flask pour la prédiction de churn client.
Expose des endpoints HTML et JSON pour utiliser le modèle entraîné.
"""

import json
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request

# Configuration
BASE_DIR = Path(__file__).resolve().parents[1]
MODEL_PATH = BASE_DIR / 'models' / 'model.joblib'
METRICS_PATH = BASE_DIR / 'metrics.json'

app = Flask(__name__, template_folder=str(BASE_DIR / 'templates'))

# Variables globales
model = None
metrics = None
feature_cols = None


def load_model_and_metrics():
    """Charge le modèle et les métriques au démarrage de l'application."""
    global model, metrics, feature_cols
    
    print("Chargement du modèle...")
    model = joblib.load(MODEL_PATH)
    print(f"✓ Modèle chargé depuis : {MODEL_PATH}")
    
    with open(METRICS_PATH, 'r', encoding='utf-8') as f:
        metrics = json.load(f)
    
    feature_cols = metrics.get('feature_cols', [])
    print(f"✓ Métriques chargées. Features attendues : {len(feature_cols)}")


def predict_churn(input_data):
    """
    Prédit le churn pour un client donné.
    
    Args:
        input_data (dict): Dictionnaire contenant les valeurs des features
    
    Returns:
        dict: Contient prediction, probability et recommandation
    """
    # Construire un DataFrame avec une seule ligne
    df = pd.DataFrame([input_data])
    
    # Prédiction
    proba = model.predict_proba(df)[0][1]  # Probabilité de la classe 1 (churn)
    prediction = 1 if proba >= 0.5 else 0
    
    # Recommandation métier
    if proba >= 0.8:
        recommandation = "Client à très haut risque : action commerciale immédiate requise."
    elif proba >= 0.5:
        recommandation = "Risque modéré : proposer une offre de fidélisation personnalisée."
    else:
        recommandation = "Risque faible : suivi normal, client stable."
    
    return {
        'prediction': int(prediction),
        'probability': float(proba),
        'recommandation': recommandation
    }


def parse_form_data(form_data):
    """
    Parse les données du formulaire et tente de convertir en types appropriés.
    
    Args:
        form_data: Données du formulaire Flask
    
    Returns:
        dict: Données parsées
    """
    parsed_data = {}
    
    for feature in feature_cols:
        value = form_data.get(feature, '')
        
        # Tentative de conversion en numérique
        try:
            # Essayer int d'abord
            if '.' not in str(value):
                parsed_data[feature] = int(value)
            else:
                parsed_data[feature] = float(value)
        except (ValueError, TypeError):
            # Garder comme string si conversion impossible
            parsed_data[feature] = value
    
    return parsed_data


@app.route('/')
def index():
    """Page d'accueil avec formulaire de prédiction."""
    return render_template('index.html', features=feature_cols)


@app.route('/predict', methods=['POST'])
def predict():
    """Endpoint pour prédiction via formulaire HTML."""
    try:
        # Parser les données du formulaire
        input_data = parse_form_data(request.form)
        
        # Prédiction
        result = predict_churn(input_data)
        
        # Formatage pour affichage
        proba_percent = result['probability'] * 100
        classe_label = "Client à risque de départ" if result['prediction'] == 1 else "Client fidèle (faible risque)"
        
        return render_template(
            'result.html',
            probability=proba_percent,
            prediction=classe_label,
            recommandation=result['recommandation'],
            input_data=input_data
        )
    
    except Exception as e:
        return f"Erreur lors de la prédiction : {str(e)}", 400


@app.route('/api/predict', methods=['POST'])
def api_predict():
    """Endpoint API JSON pour prédiction."""
    try:
        input_data = request.get_json()
        
        if not input_data:
            return jsonify({'error': 'Aucune donnée fournie'}), 400
        
        # Vérifier que toutes les features sont présentes
        missing_features = set(feature_cols) - set(input_data.keys())
        if missing_features:
            return jsonify({
                'error': 'Features manquantes',
                'missing': list(missing_features)
            }), 400
        
        # Prédiction
        result = predict_churn(input_data)
        
        return jsonify(result)
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/metrics')
def get_metrics():
    """Endpoint pour consulter les métriques du modèle."""
    return jsonify(metrics)


@app.route('/health')
def health():
    """Endpoint de santé pour vérifier que l'API fonctionne."""
    return jsonify({
        'status': 'healthy',
        'model_loaded': model is not None,
        'features_count': len(feature_cols) if feature_cols else 0
    })


if __name__ == '__main__':
    load_model_and_metrics()
    app.run(debug=True, host='0.0.0.0', port=5000)
