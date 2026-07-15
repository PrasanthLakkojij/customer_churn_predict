import pandas as pd
import numpy as np
import joblib
import sys
import json
if len(sys.argv) < 2:
    print("Usage: python predict.py '<json_data>'")
    sys.exit(1)
try:
    data = json.loads(sys.argv[1])
    df = pd.DataFrame([data])
    model = joblib.load('churn_model.pkl')
    scaler = joblib.load('scaler.pkl')
    features = ['gender', 'partner', 'dependents', 'tenure', 'contract_type', 
                'paperless_billing', 'payment_method', 'monthly_charges', 
                'total_charges', 'support_calls', 'usage_gb']
    df = df[features]
    df_scaled = scaler.transform(df)
    pred = model.predict(df_scaled)[0]
    prob = model.predict_proba(df_scaled)[0][1]
    print(json.dumps({'churn_prediction': int(pred), 'churn_probability': float(prob)}))
except Exception as e:
    print(json.dumps({'error': str(e)}))
