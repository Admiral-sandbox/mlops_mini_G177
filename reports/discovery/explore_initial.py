import os
import hashlib
import pandas as pd
import numpy as np

os.makedirs('reports', exist_ok=True)

df_train = pd.read_csv('data/train.csv')
df_later = pd.read_csv('data/later.csv')
df_holdout = pd.read_csv('data/holdout_features.csv')

out = []
def p(s=''):
    out.append(str(s))

p('================================================================================')
p('                    MP158 DATA EXPLORATION REPORT                               ')
p('================================================================================')
p()
p('1. DATASET DIMENSIONS & HASHES')
for name, df, path in [('train.csv', df_train, 'data/train.csv'),
                       ('later.csv', df_later, 'data/later.csv'),
                       ('holdout_features.csv', df_holdout, 'data/holdout_features.csv')]:
    with open(path, 'rb') as f:
        h = hashlib.sha256(f.read()).hexdigest()
    p(f'   - {name}: {df.shape[0]} rows, {df.shape[1]} columns | SHA256: {h}')
p()

p('2. TRAIN DATA TYPES & MISSING VALUES')
df_info = pd.DataFrame({
    'dtype': df_train.dtypes,
    'missing_count': df_train.isnull().sum(),
    'missing_pct': (df_train.isnull().sum() / len(df_train) * 100).round(2),
    'unique_count': df_train.nunique()
})
p(df_info.to_string())
p()

p('3. DUPLICATES IN TRAIN')
p(f'   Exact duplicate rows in train.csv: {df_train.duplicated().sum()}')
p()

p('4. DATE RANGES')
p(f'   train.csv: min={df_train["date"].min()}, max={df_train["date"].max()}')
p(f'   later.csv: min={df_later["date"].min()}, max={df_later["date"].max()}')
p(f'   holdout:   min={df_holdout["date"].min()}, max={df_holdout["date"].max()}')
p()

p('5. NUMERIC DESCRIPTIVE STATISTICS (TRAIN)')
p(df_train.describe().round(2).to_string())
p()

p('6. CATEGORICAL VALUE COUNTS (TRAIN)')
for col in ['roof_type', 'area']:
    p(f'Column: {col}')
    p(df_train[col].value_counts(dropna=False).to_string())
    p()

p('7. CATEGORICAL VALUE COUNTS (LATER - REFERENCE)')
for col in ['roof_type', 'area']:
    p(f'Column: {col}')
    p(df_later[col].value_counts(dropna=False).to_string())
    p()

p('8. TARGET (energy_kwh) DISTRIBUTION')
p(df_train['energy_kwh'].describe().round(2).to_string())
p()

p('9. GROUP-WISE NUMERICAL STATS BY AREA')
num_cols = ['panel_area_m2', 'sunshine_hours', 'temp_c', 'dust_days', 'panel_age_yr', 'cloud_cover_pct', 'energy_kwh']
for col in num_cols:
    p(f'--- Feature: {col} grouped by area ---')
    p(df_train.groupby('area', observed=False)[col].agg(['count', 'min', 'mean', 'median', 'max', 'std']).round(2).to_string())
    p()

report_text = '\n'.join(out)
with open('reports/data_exploration_report.txt', 'w', encoding='utf-8') as f:
    f.write(report_text)

print(report_text)
