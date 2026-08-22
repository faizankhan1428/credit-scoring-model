"""
Credit Scoring ML Pipeline
Handles data preprocessing, feature engineering, model training, and evaluation.
"""

import pandas as pd
import numpy as np
import pickle
import json
import os
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report
)
import warnings
warnings.filterwarnings('ignore')

# Get the directory where this script is located
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(SCRIPT_DIR)

# Paths
DATA_PATH = os.path.join(BASE_DIR, 'data', 'credit_risk_dataset.csv')
MODEL_DIR = os.path.join(BASE_DIR, 'models')
METRICS_DIR = os.path.join(BASE_DIR, 'metrics')

# Create directories if they don't exist
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(METRICS_DIR, exist_ok=True)


class CreditScoringModel:
    """Complete ML pipeline for credit scoring."""
    
    def __init__(self):
        self.model = None
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.feature_names = None
        self.metrics = {}
        self.feature_importance = {}
        
    def load_data(self):
        """Load and inspect the dataset."""
        print("Loading dataset...")
        df = pd.read_csv(DATA_PATH)
        print(f"Dataset shape: {df.shape}")
        print(f"Columns: {df.columns.tolist()}")
        return df
    
    def preprocess_data(self, df):
        """Handle missing values and encode categorical variables."""
        print("\nPreprocessing data...")
        
        # Drop irrelevant columns for prediction
        columns_to_drop = ['client_ID', 'country', 'state', 'city', 
                          'city_latitude', 'city_longitude']
        df = df.drop(columns=[col for col in columns_to_drop if col in df.columns])
        
        # Handle missing values
        numeric_columns = df.select_dtypes(include=[np.number]).columns
        categorical_columns = df.select_dtypes(include=['object']).columns
        
        # Impute numeric columns with median
        for col in numeric_columns:
            if df[col].isnull().sum() > 0:
                median_val = df[col].median()
                df[col].fillna(median_val, inplace=True)
        
        # Impute categorical columns with mode
        for col in categorical_columns:
            if df[col].isnull().sum() > 0:
                mode_val = df[col].mode()[0]
                df[col].fillna(mode_val, inplace=True)
        
        # Encode categorical variables
        for col in categorical_columns:
            if col != 'loan_status':  # Don't encode target
                le = LabelEncoder()
                df[col] = le.fit_transform(df[col].astype(str))
                self.label_encoders[col] = le
        
        print(f"Missing values after preprocessing: {df.isnull().sum().sum()}")
        return df
    
    def engineer_features(self, df):
        """Create financial health ratios and additional features."""
        print("\nEngineering features...")
        
        # Ensure required columns exist
        if 'loan_to_income_ratio' not in df.columns:
            df['loan_to_income_ratio'] = df['loan_amnt'] / (df['person_income'] + 1)
        
        if 'debt_to_income_ratio' not in df.columns:
            df['debt_to_income_ratio'] = df['other_debt'] / (df['person_income'] + 1)
        
        # Additional feature engineering
        df['income_per_age'] = df['person_income'] / (df['person_age'] + 1)
        df['loan_per_emp_length'] = df['loan_amnt'] / (df['person_emp_length'] + 1)
        df['interest_payment_burden'] = (df['loan_amnt'] * df['loan_int_rate'] / 100) / (df['person_income'] + 1)
        
        # Credit utilization buckets
        df['credit_utilization_bucket'] = pd.cut(
            df['credit_utilization_ratio'],
            bins=[0, 0.3, 0.6, 1.0],
            labels=['Low', 'Medium', 'High']
        ).astype(str)
        
        # Encode the new categorical feature
        if 'credit_utilization_bucket' in df.columns:
            le = LabelEncoder()
            df['credit_utilization_bucket'] = le.fit_transform(df['credit_utilization_bucket'])
            self.label_encoders['credit_utilization_bucket'] = le
        
        print(f"Features after engineering: {df.shape[1]}")
        return df
    
    def prepare_features(self, df):
        """Prepare features for training."""
        # Target variable
        target = 'loan_status'
        
        if target not in df.columns:
            raise ValueError(f"Target column '{target}' not found in dataset")
        
        X = df.drop(columns=[target])
        y = df[target]
        
        self.feature_names = X.columns.tolist()
        
        return X, y
    
    def train_models(self, X, y):
        """Train Random Forest and Logistic Regression models."""
        print("\nTraining models...")
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Train Random Forest
        rf_model = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            min_samples_split=10,
            random_state=42,
            n_jobs=-1
        )
        rf_model.fit(X_train, y_train)
        
        # Train Logistic Regression
        lr_model = LogisticRegression(
            max_iter=1000,
            random_state=42,
            n_jobs=-1
        )
        lr_model.fit(X_train_scaled, y_train)
        
        # Evaluate both models
        rf_metrics = self.evaluate_model(rf_model, X_test, y_test, "Random Forest")
        lr_metrics = self.evaluate_model(lr_model, X_test_scaled, y_test, "Logistic Regression")
        
        # Select best model based on F1-Score
        if rf_metrics['f1_score'] >= lr_metrics['f1_score']:
            self.model = rf_model
            self.metrics = rf_metrics
            print(f"\nSelected Model: Random Forest (F1: {rf_metrics['f1_score']:.4f})")
            
            # Get feature importance from Random Forest
            self.feature_importance = dict(zip(
                self.feature_names,
                rf_model.feature_importances_.tolist()
            ))
        else:
            self.model = lr_model
            self.metrics = lr_metrics
            print(f"\nSelected Model: Logistic Regression (F1: {lr_metrics['f1_score']:.4f})")
            
            # Get feature importance from Logistic Regression (coefficients)
            coef_abs = np.abs(lr_model.coef_[0])
            self.feature_importance = dict(zip(
                self.feature_names,
                (coef_abs / coef_abs.sum()).tolist()
            ))
        
        # Generate confusion matrix and classification report
        y_pred = self.model.predict(X_test if isinstance(self.model, RandomForestClassifier) else X_test_scaled)
        cm = confusion_matrix(y_test, y_pred)
        cr = classification_report(y_test, y_pred, output_dict=True)
        
        self.metrics['confusion_matrix'] = cm.tolist()
        self.metrics['classification_report'] = cr
        
        return X_train, X_test, y_train, y_test
    
    def evaluate_model(self, model, X_test, y_test, model_name):
        """Evaluate model performance."""
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        
        metrics = {
            'model_name': model_name,
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred),
            'recall': recall_score(y_test, y_pred),
            'f1_score': f1_score(y_test, y_pred),
            'roc_auc': roc_auc_score(y_test, y_pred_proba)
        }
        
        print(f"\n{model_name} Performance:")
        print(f"  Accuracy: {metrics['accuracy']:.4f}")
        print(f"  Precision: {metrics['precision']:.4f}")
        print(f"  Recall: {metrics['recall']:.4f}")
        print(f"  F1-Score: {metrics['f1_score']:.4f}")
        print(f"  ROC-AUC: {metrics['roc_auc']:.4f}")
        
        return metrics
    
    def save_model(self):
        """Save the trained model and artifacts."""
        print("\nSaving model and artifacts...")
        
        # Save model
        model_path = os.path.join(MODEL_DIR, 'credit_scoring_model.pkl')
        with open(model_path, 'wb') as f:
            pickle.dump(self.model, f)
        
        # Save scaler
        scaler_path = os.path.join(MODEL_DIR, 'scaler.pkl')
        with open(scaler_path, 'wb') as f:
            pickle.dump(self.scaler, f)
        
        # Save label encoders
        encoders_path = os.path.join(MODEL_DIR, 'label_encoders.pkl')
        with open(encoders_path, 'wb') as f:
            pickle.dump(self.label_encoders, f)
        
        # Save feature names
        feature_names_path = os.path.join(MODEL_DIR, 'feature_names.pkl')
        with open(feature_names_path, 'wb') as f:
            pickle.dump(self.feature_names, f)
        
        # Save metrics
        metrics_path = os.path.join(METRICS_DIR, 'model_metrics.json')
        with open(metrics_path, 'w') as f:
            json.dump(self.metrics, f, indent=2)
        
        # Save feature importance
        importance_path = os.path.join(METRICS_DIR, 'feature_importance.json')
        # Sort by importance
        sorted_importance = dict(sorted(
            self.feature_importance.items(),
            key=lambda x: x[1],
            reverse=True
        ))
        with open(importance_path, 'w') as f:
            json.dump(sorted_importance, f, indent=2)
        
        print(f"Model saved to: {model_path}")
        print(f"Metrics saved to: {metrics_path}")
        print(f"Feature importance saved to: {importance_path}")
    
    def calculate_credit_score(self, probability_default):
        """
        Convert default probability to credit score (0-1000).
        Higher probability of default = lower credit score.
        """
        # Base score of 850 (good credit)
        # Reduce score based on default probability
        credit_score = int(850 * (1 - probability_default))
        
        # Ensure score is within bounds
        credit_score = max(300, min(850, credit_score))
        
        return credit_score
    
    def get_risk_tier(self, credit_score):
        """Determine risk tier based on credit score."""
        if credit_score >= 750:
            return "Low Risk"
        elif credit_score >= 650:
            return "Medium Risk"
        else:
            return "High Risk"
    
    def run_pipeline(self):
        """Execute the complete ML pipeline."""
        print("="*60)
        print("CREDIT SCORING ML PIPELINE")
        print("="*60)
        
        # Load data
        df = self.load_data()
        
        # Preprocess
        df = self.preprocess_data(df)
        
        # Feature engineering
        df = self.engineer_features(df)
        
        # Prepare features
        X, y = self.prepare_features(df)
        
        # Train models
        self.train_models(X, y)
        
        # Save model
        self.save_model()
        
        print("\n" + "="*60)
        print("PIPELINE COMPLETED SUCCESSFULLY")
        print("="*60)
        
        return self.metrics


if __name__ == "__main__":
    # Run the pipeline
    pipeline = CreditScoringModel()
    metrics = pipeline.run_pipeline()
    
    print("\nFinal Model Metrics:")
    print(json.dumps(metrics, indent=2))
