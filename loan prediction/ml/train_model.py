import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, recall_score, f1_score, roc_auc_score, confusion_matrix
import xgboost as xgb
import joblib
import warnings
warnings.filterwarnings('ignore')

print("Loan Default Risk Prediction - Model Training")
print("=" * 50)

# 1. Generate synthetic dataset
print("Generating synthetic dataset...")
np.random.seed(42)
n_samples = 10000

data = {
    'loan_amount': np.random.normal(15000, 8000, n_samples),
    'annual_income': np.random.normal(50000, 20000, n_samples),
    'interest_rate': np.random.normal(12, 4, n_samples),
    'dti': np.random.normal(0.3, 0.15, n_samples),
    'emp_length': np.random.randint(0, 11, n_samples),
    'home_ownership': np.random.choice(['RENT', 'OWN', 'MORTGAGE'], n_samples, p=[0.4, 0.3, 0.3]),
    'credit_score': np.random.normal(650, 100, n_samples),
    'loan_purpose': np.random.choice(['debt_consolidation', 'home_improvement', 'major_purchase', 'other'], n_samples)
}

df = pd.DataFrame(data)

# Ensure realistic ranges
df['loan_amount'] = np.clip(df['loan_amount'], 1000, 50000)
df['annual_income'] = np.clip(df['annual_income'], 20000, 150000)
df['interest_rate'] = np.clip(df['interest_rate'], 5, 25)
df['dti'] = np.clip(df['dti'], 0.05, 0.8)
df['credit_score'] = np.clip(df['credit_score'], 300, 850)

# Create target variable
default_prob = (
    0.1 + 
    0.3 * (df['dti'] > 0.4) +
    0.2 * (df['credit_score'] < 600) +
    0.15 * (df['interest_rate'] > 15) +
    0.1 * (df['annual_income'] < 30000)
)

df['default'] = np.random.binomial(1, default_prob, n_samples)

print(f"Dataset shape: {df.shape}")
print(f"Default rate: {df['default'].mean():.2%}")

# 2. Data preprocessing
print("\nPreprocessing data...")
X = df.drop('default', axis=1)
y = df['default']

# Encode categorical variables
le_home = LabelEncoder()
le_purpose = LabelEncoder()

X['home_ownership_encoded'] = le_home.fit_transform(X['home_ownership'])
X['loan_purpose_encoded'] = le_purpose.fit_transform(X['loan_purpose'])

# Select features
feature_cols = ['loan_amount', 'annual_income', 'interest_rate', 'dti', 'emp_length', 
                'credit_score', 'home_ownership_encoded', 'loan_purpose_encoded']
X_processed = X[feature_cols]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X_processed, y, test_size=0.2, random_state=42, stratify=y
)

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"Training set: {X_train_scaled.shape}")
print(f"Test set: {X_test_scaled.shape}")

# 3. Train models
print("\nTraining models...")
models = {
    'Logistic Regression': LogisticRegression(random_state=42),
    'Random Forest': RandomForestClassifier(random_state=42, n_estimators=100),
    'XGBoost': xgb.XGBClassifier(random_state=42, eval_metric='logloss')
}

results = {}

for name, model in models.items():
    print(f"Training {name}...")
    
    if name == 'Logistic Regression':
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
        y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
    else:
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_pred_proba)
    
    results[name] = {
        'model': model,
        'accuracy': accuracy,
        'recall': recall,
        'f1': f1,
        'roc_auc': roc_auc
    }
    
    print(f"  Accuracy: {accuracy:.4f}, Recall: {recall:.4f}, F1: {f1:.4f}, ROC-AUC: {roc_auc:.4f}")

# 4. Select best model
print("\nModel comparison:")
comparison_df = pd.DataFrame({
    'Model': list(results.keys()),
    'Accuracy': [results[model]['accuracy'] for model in results.keys()],
    'Recall': [results[model]['recall'] for model in results.keys()],
    'F1-Score': [results[model]['f1'] for model in results.keys()],
    'ROC-AUC': [results[model]['roc_auc'] for model in results.keys()]
})

print(comparison_df.round(4))

best_model_name = comparison_df.loc[comparison_df['ROC-AUC'].idxmax(), 'Model']
best_model = results[best_model_name]['model']
print(f"\nBest model: {best_model_name}")

# 5. Hyperparameter tuning
print(f"\nTuning {best_model_name}...")
if best_model_name == 'Random Forest':
    param_grid = {'n_estimators': [100, 200], 'max_depth': [10, 20]}
    grid_search = GridSearchCV(RandomForestClassifier(random_state=42), param_grid, cv=3, scoring='roc_auc')
    grid_search.fit(X_train, y_train)
elif best_model_name == 'XGBoost':
    param_grid = {'n_estimators': [100, 200], 'max_depth': [3, 6]}
    grid_search = GridSearchCV(xgb.XGBClassifier(random_state=42, eval_metric='logloss'), param_grid, cv=3, scoring='roc_auc')
    grid_search.fit(X_train, y_train)
else:
    param_grid = {'C': [0.1, 1, 10]}
    grid_search = GridSearchCV(LogisticRegression(random_state=42), param_grid, cv=3, scoring='roc_auc')
    grid_search.fit(X_train_scaled, y_train)

print(f"Best parameters: {grid_search.best_params_}")
print(f"Best CV score: {grid_search.best_score_:.4f}")

final_model = grid_search.best_estimator_

# 6. Save model and preprocessors
print("\nSaving model and preprocessors...")
joblib.dump(final_model, '../backend/model.pkl')
joblib.dump(scaler, '../backend/scaler.pkl')
joblib.dump(le_home, '../backend/le_home.pkl')
joblib.dump(le_purpose, '../backend/le_purpose.pkl')
joblib.dump(feature_cols, '../backend/feature_cols.pkl')

# Save dataset
df.to_csv('dataset.csv', index=False)

print("Model training completed successfully!")
print(f"Files saved:")
print("  - ../backend/model.pkl")
print("  - ../backend/scaler.pkl")
print("  - ../backend/le_home.pkl")
print("  - ../backend/le_purpose.pkl")
print("  - ../backend/feature_cols.pkl")
print("  - dataset.csv")

# 7. Test prediction
print("\nTesting prediction function...")
def test_prediction():
    input_data = pd.DataFrame({
        'loan_amount': [25000],
        'annual_income': [45000],
        'interest_rate': [15.5],
        'dti': [0.45],
        'emp_length': [3],
        'credit_score': [580],
        'home_ownership_encoded': [le_home.transform(['RENT'])[0]],
        'loan_purpose_encoded': [le_purpose.transform(['debt_consolidation'])[0]]
    })
    
    if best_model_name == 'Logistic Regression':
        input_scaled = scaler.transform(input_data)
        prediction = final_model.predict(input_scaled)[0]
        probability = final_model.predict_proba(input_scaled)[0, 1]
    else:
        prediction = final_model.predict(input_data)[0]
        probability = final_model.predict_proba(input_data)[0, 1]
    
    return prediction, probability

test_pred, test_prob = test_prediction()
print(f"Test prediction: {test_pred} (Default probability: {test_prob:.4f})")

print("\nReady to start the backend API!")
print("Run: cd ../backend && python app.py")