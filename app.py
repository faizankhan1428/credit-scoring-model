"""
Credit Scoring Backend API
Flask application with prediction and metrics endpoints.
"""

import os
import pickle
import json
import numpy as np
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import pandas as pd

# Get the directory where this script is located
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# Paths
MODEL_PATH = os.path.join(SCRIPT_DIR, 'models', 'credit_scoring_model.pkl')
SCALER_PATH = os.path.join(SCRIPT_DIR, 'models', 'scaler.pkl')
ENCODERS_PATH = os.path.join(SCRIPT_DIR, 'models', 'label_encoders.pkl')
FEATURE_NAMES_PATH = os.path.join(SCRIPT_DIR, 'models', 'feature_names.pkl')
METRICS_PATH = os.path.join(SCRIPT_DIR, 'metrics', 'model_metrics.json')
FEATURE_IMPORTANCE_PATH = os.path.join(SCRIPT_DIR, 'metrics', 'feature_importance.json')

app = Flask(__name__)
CORS(app)

# Load model and artifacts
model = None
scaler = None
label_encoders = None
feature_names = None
metrics = None
feature_importance = None


def load_artifacts():
    """Load model and preprocessing artifacts."""
    global model, scaler, label_encoders, feature_names, metrics, feature_importance
    
    print("Loading model artifacts...")
    
    with open(MODEL_PATH, 'rb') as f:
        model = pickle.load(f)
    
    with open(SCALER_PATH, 'rb') as f:
        scaler = pickle.load(f)
    
    with open(ENCODERS_PATH, 'rb') as f:
        label_encoders = pickle.load(f)
    
    with open(FEATURE_NAMES_PATH, 'rb') as f:
        feature_names = pickle.load(f)
    
    with open(METRICS_PATH, 'r') as f:
        metrics = json.load(f)
    
    with open(FEATURE_IMPORTANCE_PATH, 'r') as f:
        feature_importance = json.load(f)
    
    print("Artifacts loaded successfully!")


def calculate_credit_score(probability_default):
    """Convert default probability to credit score (300-850)."""
    credit_score = int(850 * (1 - probability_default))
    credit_score = max(300, min(850, credit_score))
    return credit_score


def get_risk_tier(credit_score):
    """Determine risk tier based on credit score."""
    if credit_score >= 750:
        return "Low Risk"
    elif credit_score >= 650:
        return "Medium Risk"
    else:
        return "High Risk"


def preprocess_input(data):
    """Preprocess input data for prediction."""
    # Convert to DataFrame
    df = pd.DataFrame([data])
    
    # Handle missing values
    for col in df.columns:
        if df[col].isnull().sum() > 0:
            if df[col].dtype in ['int64', 'float64']:
                df[col].fillna(0, inplace=True)
            else:
                df[col].fillna('Unknown', inplace=True)
    
    # Encode categorical variables
    for col, encoder in label_encoders.items():
        if col in df.columns:
            # Handle unseen categories
            unique_values = set(df[col].unique())
            encoder_classes = set(encoder.classes_)
            
            # Map unseen categories to 'Unknown' or a default value
            for val in unique_values:
                if val not in encoder_classes:
                    df[col] = df[col].replace(val, encoder.classes_[0])
            
            df[col] = encoder.transform(df[col].astype(str))
    
    # Feature engineering
    if 'loan_to_income_ratio' not in df.columns:
        df['loan_to_income_ratio'] = df['loan_amnt'] / (df['person_income'] + 1)
    
    if 'debt_to_income_ratio' not in df.columns:
        df['debt_to_income_ratio'] = df['other_debt'] / (df['person_income'] + 1)
    
    df['income_per_age'] = df['person_income'] / (df['person_age'] + 1)
    df['loan_per_emp_length'] = df['loan_amnt'] / (df['person_emp_length'] + 1)
    df['interest_payment_burden'] = (df['loan_amnt'] * df['loan_int_rate'] / 100) / (df['person_income'] + 1)
    
    # Credit utilization buckets
    df['credit_utilization_bucket'] = pd.cut(
        df['credit_utilization_ratio'],
        bins=[0, 0.3, 0.6, 1.0],
        labels=['Low', 'Medium', 'High']
    ).astype(str)
    
    # Encode credit utilization bucket
    if 'credit_utilization_bucket' in label_encoders:
        encoder = label_encoders['credit_utilization_bucket']
        df['credit_utilization_bucket'] = encoder.transform(df['credit_utilization_bucket'])
    
    # Ensure all required features are present
    for feat in feature_names:
        if feat not in df.columns:
            df[feat] = 0
    
    # Reorder columns to match training data
    df = df[feature_names]
    
    return df


def get_contributing_factors(data, probability_default):
    """Get feature contributions to the prediction."""
    contributions = []
    
    # Calculate feature impact based on feature importance
    for feature, importance in feature_importance.items():
        if feature in data:
            value = data[feature]
            
            # Determine if this feature increases or decreases risk
            # This is a simplified approach - in production, use SHAP values
            impact_direction = "increases" if probability_default > 0.5 else "decreases"
            
            contributions.append({
                'feature': feature.replace('_', ' ').title(),
                'value': float(value),
                'importance': float(importance),
                'impact': impact_direction
            })
    
    # Sort by importance and return top 5
    contributions.sort(key=lambda x: x['importance'], reverse=True)
    return contributions[:5]


@app.route('/')
def index():
    """Serve the main page."""
    return render_template('index.html')


@app.route('/api/predict', methods=['POST'])
def predict():
    """Predict credit score and risk tier."""
    try:
        # Get input data
        data = request.json
        
        # Validate required fields
        required_fields = [
            'person_age', 'person_income', 'person_home_ownership',
            'person_emp_length', 'loan_intent', 'loan_grade',
            'loan_amnt', 'loan_int_rate', 'loan_percent_income',
            'cb_person_default_on_file', 'cb_person_cred_hist_length',
            'gender', 'marital_status', 'education_level',
            'employment_type', 'loan_term_months', 'other_debt',
            'open_accounts', 'credit_utilization_ratio', 'past_delinquencies'
        ]
        
        missing_fields = [field for field in required_fields if field not in data]
        if missing_fields:
            return jsonify({
                'error': f'Missing required fields: {", ".join(missing_fields)}'
            }), 400
        
        # Preprocess input
        processed_data = preprocess_input(data)
        
        # Make prediction
        prediction = model.predict(processed_data)[0]
        probability_default = model.predict_proba(processed_data)[0][1]
        
        # Calculate credit score and risk tier
        credit_score = calculate_credit_score(probability_default)
        risk_tier = get_risk_tier(credit_score)
        
        # Get contributing factors
        input_dict = processed_data.iloc[0].to_dict()
        contributing_factors = get_contributing_factors(input_dict, probability_default)
        
        # Return response
        return jsonify({
            'success': True,
            'prediction': int(prediction),
            'probability_default': float(probability_default),
            'credit_score': credit_score,
            'risk_tier': risk_tier,
            'contributing_factors': contributing_factors
        })
    
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


@app.route('/api/metrics', methods=['GET'])
def get_metrics():
    """Return model performance metrics."""
    try:
        return jsonify({
            'success': True,
            'metrics': {
                'model_name': metrics['model_name'],
                'accuracy': metrics['accuracy'],
                'precision': metrics['precision'],
                'recall': metrics['recall'],
                'f1_score': metrics['f1_score'],
                'roc_auc': metrics['roc_auc'],
                'confusion_matrix': metrics['confusion_matrix']
            },
            'feature_importance': feature_importance
        })
    
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


@app.route('/api/health', methods=['GET'])
def health():
    """Health check endpoint."""
    return jsonify({
        'status': 'healthy',
        'model_loaded': model is not None
    })


# Load artifacts on startup
load_artifacts()

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
