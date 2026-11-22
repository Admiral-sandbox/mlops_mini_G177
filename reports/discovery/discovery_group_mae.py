import joblib
import pandas as pd
import numpy as np

model = joblib.load('models/model.joblib')
df_later = pd.read_csv('data/processed/later_cleaned.csv')

features = ['panel_area_m2', 'sunshine_hours', 'temp_c', 'dust_days', 'panel_age_yr', 'cloud_cover_pct', 'roof_type', 'area']
X_later = df_later[features]
y_later = df_later['energy_kwh']

preds = model.predict(X_later)
df_later['pred'] = preds
df_later['abs_err'] = (df_later['energy_kwh'] - df_later['pred']).abs()

print('Overall MAE on later.csv:', round(float(df_later['abs_err'].mean()), 4))
group_mae = {}
for grp, grp_df in df_later.groupby('area'):
    mae_val = round(float(grp_df['abs_err'].mean()), 4)
    group_mae[grp] = mae_val
    print(f'Area: {grp} | MAE: {mae_val} | Count: {len(grp_df)}')

worst_group = max(group_mae, key=group_mae.get)
print('Worst served group:', worst_group)
