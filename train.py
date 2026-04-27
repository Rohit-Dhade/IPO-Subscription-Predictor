import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix

print("Loading data...")
df = pd.read_excel('Initial Public Offering.xlsx')

print(f"Original shape: {df.shape}")

# Preprocessing
df['Total'] = pd.to_numeric(df['Total'], errors='coerce')
df = df.dropna(subset=['Total'])
df['oversubscribed'] = (df['Total'] >= 1).astype(int)

# Extract features
df['Date'] = pd.to_datetime(df['Date'], errors='coerce')
df = df.dropna(subset=['Date'])
df['Year'] = df['Date'].dt.year
df['Month'] = df['Date'].dt.month
df['Quarter'] = df['Date'].dt.quarter

# Convert numeric properly
df['Issue_Size(crores)'] = pd.to_numeric(df['Issue_Size(crores)'], errors='coerce')
df['Offer Price'] = pd.to_numeric(df['Offer Price'], errors='coerce')

df = df.dropna(subset=['Issue_Size(crores)', 'Offer Price'])
df['Is_SME'] = (df['Issue_Size(crores)'] < 100).astype(int)
df['Log_Issue_Size'] = np.log1p(df['Issue_Size(crores)'])

# Sort chronologically to compute Market Momentum without data leakage
df = df.sort_values(by='Date').reset_index(drop=True)
df['Market_Momentum'] = df['oversubscribed'].shift(1).rolling(window=5, min_periods=1).mean().fillna(0)

# Select Final features
features = ['Log_Issue_Size', 'Offer Price', 'Year', 'Month', 'Quarter', 'Is_SME', 'Market_Momentum']
target = 'oversubscribed'

dfForML = df[features + [target, 'Date']]
print(f"Shape after dropna on features: {dfForML.shape}")

X = dfForML[features]
y = dfForML[target]

# Train-test split (Chronological)
train_mask = dfForML['Year'] < 2023
test_mask = dfForML['Year'] >= 2023

X_train = X[train_mask]
y_train = y[train_mask]
X_test = X[test_mask]
y_test = y[test_mask]

print(f"X_train shape: {X_train.shape}")
print(f"X_test shape: {X_test.shape}")
print(f"Training Set 'oversubscribed' distribution:\n{y_train.value_counts()}")
print(f"Test Set 'oversubscribed' distribution:\n{y_test.value_counts()}")

# Feature scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

def evaluate_model(model, name, X_t, y_t):
    preds = model.predict(X_t)
    probs = model.predict_proba(X_t)[:, 1]
    print(f"--- {name} ---")
    print(f"Accuracy:  {accuracy_score(y_t, preds):.4f}")
    
    # if there is more than 1 class in truth
    if len(np.unique(y_t)) > 1:
        print(f"Precision: {precision_score(y_t, preds, zero_division=0):.4f}")
        print(f"Recall:    {recall_score(y_t, preds, zero_division=0):.4f}")
        print(f"F1-Score:  {f1_score(y_t, preds, zero_division=0):.4f}")
        try:
            print(f"ROC-AUC:   {roc_auc_score(y_t, probs):.4f}")
        except Exception as e:
            pass
    print()

# 1. Logistic Regression
lr = LogisticRegression(class_weight='balanced')
lr.fit(X_train_scaled, y_train)
evaluate_model(lr, "Logistic Regression", X_test_scaled, y_test)

# 2. Random Forest
rf = RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=42)
rf.fit(X_train_scaled, y_train)
evaluate_model(rf, "Random Forest", X_test_scaled, y_test)

# 3. XGBoost
try:
    import xgboost as xgb
    from collections import Counter
    counter = Counter(y_train)
    # the target is highly imbalanced in favor of 1.
    spw = counter[0]/counter[1] if counter[1] > 0 else 1.0
    
    xg_model = xgb.XGBClassifier(
        use_label_encoder=False, 
        eval_metric='logloss', 
        random_state=42, 
        scale_pos_weight=spw
    )
    xg_model.fit(X_train_scaled, y_train)
    evaluate_model(xg_model, "XGBoost", X_test_scaled, y_test)
    best_model = xg_model
except ImportError:
    print("XGBoost not installed. Falling back to Random Forest as best model.")
    best_model = rf

# Save best model
joblib.dump(best_model, 'model.pkl')
joblib.dump(scaler, 'scaler.pkl')
print("Saved best model to 'model.pkl' and 'scaler.pkl'")
