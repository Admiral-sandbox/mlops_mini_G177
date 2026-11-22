import joblib
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from mp158.feature_engineering import build_full_pipeline

# 1. Load data
df_train = pd.read_csv('data/processed/train_cleaned.csv')
df_later = pd.read_csv('data/processed/later_cleaned.csv')

# 2. Sort later.csv by date
df_later_sorted = df_later.sort_values('date').reset_index(drop=True)

# 3. Split 70% / 30%
n_later = len(df_later_sorted)
split_idx = int(n_later * 0.70)
later_retrain = df_later_sorted.iloc[:split_idx].copy()
later_check = df_later_sorted.iloc[split_idx:].copy()

print(f"Total later rows: {n_later}")
print(f"Later retrain (70%): {len(later_retrain)} rows ({later_retrain['date'].min()} to {later_retrain['date'].max()})")
print(f"Later check (30%): {len(later_check)} rows ({later_check['date'].min()} to {later_check['date'].max()})")

features = ['panel_area_m2', 'sunshine_hours', 'temp_c', 'dust_days', 'panel_age_yr', 'cloud_cover_pct', 'roof_type', 'area']
target = 'energy_kwh'

# 4. Evaluate v1 on check dataset (last 30%)
v1_model = joblib.load('models/model.joblib')
X_check = later_check[features]
y_check = later_check[target]

y_pred_v1 = v1_model.predict(X_check)
mae_v1 = float(np.mean(np.abs(y_check - y_pred_v1)))

# 5. Train v2 on train_cleaned + later_retrain (first 70%)
df_combined = pd.concat([df_train, later_retrain], ignore_index=True)
print(f"Combined retrain dataset: {len(df_combined)} rows")

X_comb = df_combined[features]
y_comb = df_combined[target]

# Train v2 using candidate regressors (e.g. LinearRegression or HistGradientBoosting or GradientBoosting)
# Let's test multiple candidates for v2:
candidates = {
    'linear_regression': LinearRegression(fit_intercept=True),
}
for name, clf in candidates.items():
    pipe_v2 = build_full_pipeline(clf)
    pipe_v2.fit(X_comb, y_comb)
    y_pred_v2 = pipe_v2.predict(X_check)
    mae_v2 = float(np.mean(np.abs(y_check - y_pred_v2)))
    
    improvement_pct = ((mae_v1 - mae_v2) / mae_v1) * 100.0
    threshold_mae = mae_v1 * 0.88
    promote = mae_v2 <= threshold_mae
    
    print(f"\nModel {name}:")
    print(f"  MAE v1 on check: {mae_v1:.4f}")
    print(f"  MAE v2 on check: {mae_v2:.4f}")
    print(f"  Improvement: {improvement_pct:.2f}%")
    print(f"  Promotion threshold (MAE_v1 * 0.88): {threshold_mae:.4f}")
    print(f"  Decision: {'promote' if promote else 'keep'}")
