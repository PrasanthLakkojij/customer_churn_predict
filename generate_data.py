import pandas as pd
import numpy as np
np.random.seed(42)
n_samples = 5000
customer_ids = [f"CUST-{i:04d}" for i in range(1, n_samples + 1)]
gender = np.random.choice([0, 1], size=n_samples, p=[0.5, 0.5])
partner = np.random.choice([0, 1], size=n_samples, p=[0.4, 0.6])
dependents = np.random.choice([0, 1], size=n_samples, p=[0.7, 0.3])
tenure = np.random.randint(1, 73, size=n_samples)
contract_type = np.random.choice([0, 1, 2], size=n_samples, p=[0.55, 0.20, 0.25])
paperless_billing = np.random.choice([0, 1], size=n_samples, p=[0.35, 0.65])
payment_method = np.random.choice([0, 1, 2, 3], size=n_samples, p=[0.3, 0.2, 0.25, 0.25])
monthly_charges = np.random.uniform(18.25, 118.75, size=n_samples)
total_charges = tenure * monthly_charges * np.random.uniform(0.98, 1.02, size=n_samples)
support_calls = np.random.poisson(lam=1.2, size=n_samples)
usage_gb = np.random.uniform(5, 500, size=n_samples)
logit = (
    2.5 * (support_calls >= 3)
    - 0.08 * tenure
    - 1.5 * contract_type
    + 0.015 * monthly_charges
    - 0.5 * dependents
    - 0.2
)
churn_prob = 1 / (1 + np.exp(-logit))
churn = (np.random.uniform(0, 1, size=n_samples) < churn_prob).astype(int)
df = pd.DataFrame({
    'customer_id': customer_ids,
    'gender': gender,
    'partner': partner,
    'dependents': dependents,
    'tenure': tenure,
    'contract_type': contract_type,
    'paperless_billing': paperless_billing,
    'payment_method': payment_method,
    'monthly_charges': np.round(monthly_charges, 2),
    'total_charges': np.round(total_charges, 2),
    'support_calls': support_calls,
    'usage_gb': np.round(usage_gb, 1),
    'churn': churn
})
df.to_csv('customer_churn_data.csv', index=False)
