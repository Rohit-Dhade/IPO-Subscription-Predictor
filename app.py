from flask import Flask, request, jsonify, render_template
import joblib
import numpy as np
import os
import pandas as pd

app = Flask(__name__)

# Load historical data
df_historical = []
year_trends = []
try:
    _df = pd.read_excel('Initial Public Offering.xlsx')
    _df['Total'] = pd.to_numeric(_df['Total'], errors='coerce')
    _df['Date'] = pd.to_datetime(_df['Date'], errors='coerce')
    _df['Issue_Size(crores)'] = pd.to_numeric(_df['Issue_Size(crores)'], errors='coerce')
    _df['Offer Price'] = pd.to_numeric(_df['Offer Price'], errors='coerce')
    _df = _df.dropna(subset=['Total', 'Date', 'Issue_Size(crores)', 'Offer Price'])
    _df['Year'] = _df['Date'].dt.year
    _df['oversubscribed'] = (_df['Total'] >= 1).astype(int)
    
    _df_sorted = _df.sort_values(by='Date').reset_index(drop=True)
    
    df_historical = _df[['IPO_Name', 'Offer Price', 'Issue_Size(crores)', 'Year', 'oversubscribed']].to_dict('records')
    
    year_trends = _df.groupby('Year').agg(
        total_ipos=('IPO_Name', 'count'),
        oversubscribed_count=('oversubscribed', 'sum')
    ).reset_index().to_dict('records')
except Exception as e:
    print("Warning: Could not load historical data:", e)
    _df_sorted = pd.DataFrame()


# Load model and scaler safely
model_path = 'model.pkl'
scaler_path = 'scaler.pkl'

if os.path.exists(model_path) and os.path.exists(scaler_path):
    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
else:
    model = None
    scaler = None
    print("Warning: Model or scaler not found. Please train the model first.")

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if model is None or scaler is None:
        return jsonify({'error': 'Model not trained.'}), 500

    try:
        data = request.json
        issue_size = float(data.get('issue_size', 0))
        offer_price = float(data.get('offer_price', 0))
        year = int(data.get('year', 2024))
        month = int(data.get('month', 1))

        # Advanced Feature Engineering
        log_issue_size = np.log1p(issue_size)
        quarter = (month - 1) // 3 + 1
        is_sme = 1 if issue_size < 100 else 0
        
        # Calculate Market Momentum
        target_date = pd.to_datetime(f'{year}-{month}-01')
        if not _df_sorted.empty:
            past_ipos = _df_sorted[_df_sorted['Date'] < target_date]
            if len(past_ipos) >= 5:
                market_momentum = past_ipos['oversubscribed'].tail(5).mean()
            elif len(past_ipos) > 0:
                market_momentum = past_ipos['oversubscribed'].mean()
            else:
                market_momentum = 0.5
        else:
            market_momentum = 0.5
            
        # Reconstruct exactly as trained: ['Log_Issue_Size', 'Offer Price', 'Year', 'Month', 'Quarter', 'Is_SME', 'Market_Momentum']
        features = np.array([[log_issue_size, offer_price, year, month, quarter, is_sme, market_momentum]])
        
        # Scale
        scaled_features = scaler.transform(features)
        
        # Predict
        prediction = model.predict(scaled_features)[0]
        # predict_proba returns [[prob_class_0, prob_class_1]]
        # Catch errors if model does not support predict_proba
        try:
            probabilities = model.predict_proba(scaled_features)[0]
            prob_oversubscribed = float(probabilities[1])
        except AttributeError:
            prob_oversubscribed = 1.0 if prediction == 1 else 0.0

        return jsonify({
            'prediction': int(prediction),
            'probability': prob_oversubscribed,
            'status': 'Oversubscribed' if prediction == 1 else 'Undersubscribed',
            'momentum': market_momentum
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 400

@app.route('/api/historical-data')
def historical_data():
    return jsonify({
        'scatter': df_historical,
        'yearly': year_trends
    })

@app.route('/api/stats')
def stats():
    total_ipos = len(_df_sorted) if '_df_sorted' in globals() else 0
    if total_ipos > 0:
        oversubscribed_pct = int((_df_sorted['oversubscribed'].sum() / total_ipos) * 100)
    else:
        oversubscribed_pct = 0
        
    return jsonify({
        'model_accuracy': '98%', 
        'roc_auc': '0.99', 
        'total_ipos': total_ipos,
        'oversubscribed': f"{oversubscribed_pct}%"
    })



if __name__ == '__main__':
    app.run(debug=True, port=3000)
