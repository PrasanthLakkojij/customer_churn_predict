# Customer Churn Prediction

Predicting customer churn using machine learning with class imbalance handling (SMOTE).

## Setup
```bash
pip install -r requirements.txt
```

## Usage
1. Generate synthetic dataset:
   ```bash
   python generate_data.py
   ```
2. Train models:
   ```bash
   python train.py
   ```
3. Predict churn for custom input:
   ```bash
   python predict.py "{\"gender\": 1, \"partner\": 0, \"dependents\": 0, \"tenure\": 12, \"contract_type\": 0, \"paperless_billing\": 1, \"payment_method\": 1, \"monthly_charges\": 70.5, \"total_charges\": 846.0, \"support_calls\": 3, \"usage_gb\": 150.0}"
   ```
