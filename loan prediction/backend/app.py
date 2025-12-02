from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import joblib
import pandas as pd
import numpy as np
import os

app = Flask(__name__, static_folder='../frontend', static_url_path='')
CORS(app)

# Load model and preprocessors
try:
    model = joblib.load('model.pkl')
    scaler = joblib.load('scaler.pkl')
    le_home = joblib.load('le_home.pkl')
    le_purpose = joblib.load('le_purpose.pkl')
    feature_cols = joblib.load('feature_cols.pkl')
    print("Model and preprocessors loaded successfully!")
except Exception as e:
    print(f"Error loading model: {e}")
    model = None

@app.route('/')
def index():
    """Serve the login page first"""
    return send_from_directory('../frontend', 'login.html')

@app.route('/dashboard')
def dashboard():
    """Serve the main prediction page"""
    return send_from_directory('../frontend', 'index.html')

@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'model_loaded': model is not None,
        'message': 'Loan Default Prediction API is running'
    })

@app.route('/predict', methods=['POST'])
def predict():
    """Predict loan default risk"""
    try:
        if model is None:
            return jsonify({'error': 'Model not loaded'}), 500
        
        # Get input data
        data = request.get_json()
        
        # Validate required fields
        required_fields = ['loan_amount', 'annual_income', 'interest_rate', 'dti', 
                          'emp_length', 'home_ownership', 'credit_score', 'loan_purpose']
        
        for field in required_fields:
            if field not in data:
                return jsonify({'error': f'Missing field: {field}'}), 400
        
        # Validate home_ownership and loan_purpose values
        valid_home_ownership = ['RENT', 'OWN', 'MORTGAGE']
        valid_loan_purpose = ['debt_consolidation', 'home_improvement', 'major_purchase', 'other']
        
        if data['home_ownership'] not in valid_home_ownership:
            return jsonify({'error': f'Invalid home_ownership. Must be one of: {valid_home_ownership}'}), 400
        
        if data['loan_purpose'] not in valid_loan_purpose:
            return jsonify({'error': f'Invalid loan_purpose. Must be one of: {valid_loan_purpose}'}), 400
        
        # Prepare input data
        input_data = pd.DataFrame({
            'loan_amount': [float(data['loan_amount'])],
            'annual_income': [float(data['annual_income'])],
            'interest_rate': [float(data['interest_rate'])],
            'dti': [float(data['dti'])],
            'emp_length': [int(data['emp_length'])],
            'credit_score': [float(data['credit_score'])],
            'home_ownership_encoded': [le_home.transform([data['home_ownership']])[0]],
            'loan_purpose_encoded': [le_purpose.transform([data['loan_purpose']])[0]]
        })
        
        # Make prediction
        if 'LogisticRegression' in str(type(model)):
            input_scaled = scaler.transform(input_data)
            prediction = model.predict(input_scaled)[0]
            probability = model.predict_proba(input_scaled)[0, 1]
        else:
            prediction = model.predict(input_data)[0]
            probability = model.predict_proba(input_data)[0, 1]
        
        # Get feature importance for explanation
        explanation = []
        if hasattr(model, 'feature_importances_'):
            importance_dict = dict(zip(feature_cols, model.feature_importances_))
            top_features = sorted(importance_dict.items(), key=lambda x: x[1], reverse=True)[:3]
            
            feature_names_map = {
                'loan_amount': 'Loan Amount',
                'annual_income': 'Annual Income',
                'interest_rate': 'Interest Rate',
                'dti': 'Debt-to-Income Ratio',
                'emp_length': 'Employment Length',
                'credit_score': 'Credit Score',
                'home_ownership_encoded': 'Home Ownership',
                'loan_purpose_encoded': 'Loan Purpose'
            }
            
            for feature, importance in top_features:
                explanation.append({
                    'feature': feature_names_map.get(feature, feature),
                    'importance': round(importance, 4)
                })
        
        # Determine risk level
        if probability < 0.3:
            risk_level = 'Low'
        elif probability < 0.6:
            risk_level = 'Medium'
        else:
            risk_level = 'High'
        
        return jsonify({
            'predicted_class': int(prediction),
            'predicted_probability': round(probability, 4),
            'risk_level': risk_level,
            'explanation': explanation,
            'status': 'success'
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    print("Starting Loan Default Prediction API...")
    print("API endpoints:")
    print("- GET /health - Health check")
    print("- POST /predict - Predict loan default risk")
    app.run(debug=True, host='127.0.0.1', port=5000)