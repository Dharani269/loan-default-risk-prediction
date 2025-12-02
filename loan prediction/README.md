# 🏦 Loan Default Risk Prediction System

A complete end-to-end Machine Learning project that predicts loan default risk using Python, Flask, and a web interface.

## 📋 Project Overview

This system helps financial institutions assess the risk of loan defaults by analyzing various borrower characteristics and loan parameters. The project includes:

- **Machine Learning Pipeline**: Data preprocessing, model training, and evaluation
- **REST API Backend**: Flask-based API for predictions
- **Web Frontend**: Interactive user interface for risk assessment
- **Model Comparison**: Logistic Regression, Random Forest, and XGBoost

## 🏗️ Project Structure

```
loan_default_project/
│
├── backend/
│   ├── app.py                 # Flask API server
│   ├── model.pkl              # Trained ML model (generated)
│   ├── scaler.pkl             # Feature scaler (generated)
│   ├── le_home.pkl            # Home ownership encoder (generated)
│   ├── le_purpose.pkl         # Loan purpose encoder (generated)
│   └── feature_cols.pkl       # Feature columns (generated)
│
├── ml/
│   ├── train_model.ipynb      # ML training notebook
│   └── dataset.csv            # Generated dataset (created during training)
│
├── frontend/
│   ├── index.html             # Main web interface
│   ├── script.js              # Frontend JavaScript logic
│   └── style.css              # Styling and responsive design
│
├── requirements.txt           # Python dependencies
└── README.md                  # This file
```

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Train the ML Model

Open and run the Jupyter notebook:

```bash
jupyter notebook ml/train_model.ipynb
```

**Important**: Run all cells in the notebook to:
- Generate synthetic dataset
- Train and compare ML models
- Save the best model and preprocessors
- Create evaluation plots and metrics

### 3. Start the Backend API

```bash
cd backend
python app.py
```

The API will start on `http://localhost:5000`

### 4. Open the Frontend

Open `frontend/index.html` in your web browser, or serve it locally:

```bash
cd frontend
python -m http.server 8000
```

Then visit `http://localhost:8000`

## 🔧 API Usage

### Health Check
```bash
GET http://localhost:5000/health
```

### Predict Default Risk
```bash
POST http://localhost:5000/predict
Content-Type: application/json

{
    "loan_amount": 25000,
    "annual_income": 45000,
    "interest_rate": 15.5,
    "dti": 0.45,
    "emp_length": 3,
    "home_ownership": "RENT",
    "credit_score": 580,
    "loan_purpose": "debt_consolidation"
}
```

**Response:**
```json
{
    "predicted_class": 1,
    "predicted_probability": 0.7234,
    "risk_level": "High",
    "explanation": [
        {"feature": "Credit Score", "importance": 0.2845},
        {"feature": "Debt-to-Income Ratio", "importance": 0.2156},
        {"feature": "Interest Rate", "importance": 0.1789}
    ],
    "status": "success"
}
```

## 📊 Model Performance

The system compares three ML algorithms:

- **Logistic Regression**: Baseline linear model
- **Random Forest**: Ensemble method with feature importance
- **XGBoost**: Gradient boosting for optimal performance

Key metrics evaluated:
- **Accuracy**: Overall prediction correctness
- **Recall**: Ability to identify actual defaults
- **F1-Score**: Balance between precision and recall
- **ROC-AUC**: Area under the ROC curve

## 🎯 Features

### Input Parameters
- **Loan Amount**: $1,000 - $50,000
- **Annual Income**: $20,000 - $150,000
- **Interest Rate**: 5% - 25%
- **Debt-to-Income Ratio**: 0.05 - 0.8
- **Employment Length**: 0-10 years
- **Home Ownership**: Rent, Own, Mortgage
- **Credit Score**: 300-850
- **Loan Purpose**: Debt consolidation, Home improvement, Major purchase, Other

### Output
- **Risk Level**: Low, Medium, High
- **Default Probability**: Percentage likelihood
- **Feature Importance**: Top 3 contributing factors

## 🛠️ Technical Details

### Machine Learning Pipeline
1. **Data Generation**: Synthetic dataset with realistic correlations
2. **EDA**: Comprehensive exploratory data analysis
3. **Preprocessing**: Encoding, scaling, feature selection
4. **Model Training**: Multiple algorithms with cross-validation
5. **Hyperparameter Tuning**: Grid search optimization
6. **Evaluation**: Multiple metrics and confusion matrices

### Backend Architecture
- **Flask**: Lightweight web framework
- **CORS**: Cross-origin resource sharing enabled
- **Error Handling**: Comprehensive input validation
- **Model Loading**: Efficient joblib serialization

### Frontend Features
- **Responsive Design**: Mobile-friendly interface
- **Real-time Validation**: Client-side input checking
- **Visual Feedback**: Color-coded risk levels
- **API Integration**: Fetch-based communication
- **Sample Data**: One-click form filling for testing

## 🔍 Troubleshooting

### Common Issues

1. **"Model not loaded" error**
   - Run the ML training notebook first
   - Ensure all cells execute successfully
   - Check that .pkl files are created in backend/

2. **"Cannot connect to API" error**
   - Start the Flask backend server
   - Verify it's running on port 5000
   - Check for firewall/antivirus blocking

3. **Import errors**
   - Install all requirements: `pip install -r requirements.txt`
   - Use Python 3.8+ for compatibility

4. **Frontend not loading**
   - Open index.html directly in browser
   - Or serve via local HTTP server
   - Check browser console for JavaScript errors

## 📈 Model Insights

### Key Risk Factors
1. **Credit Score**: Lower scores indicate higher risk
2. **Debt-to-Income Ratio**: Higher ratios suggest financial stress
3. **Interest Rate**: Higher rates often correlate with riskier loans
4. **Annual Income**: Lower income may indicate repayment difficulty

### Risk Thresholds
- **Low Risk**: < 30% default probability
- **Medium Risk**: 30-60% default probability  
- **High Risk**: > 60% default probability

## 🔮 Future Enhancements

- **Database Integration**: Store predictions and user data
- **Advanced Models**: Deep learning, ensemble methods
- **Real-time Monitoring**: Model drift detection
- **A/B Testing**: Compare model versions
- **Explainable AI**: SHAP values for interpretability
- **Authentication**: User management and security
- **Batch Processing**: Multiple loan assessments

## ⚠️ Disclaimer

This is a demonstration system for educational purposes only. It should not be used for actual financial decisions without proper validation, regulatory compliance, and risk management procedures.

## 📝 License

This project is open source and available under the MIT License.

---

**Built with ❤️ for learning Machine Learning and Full-Stack Development**