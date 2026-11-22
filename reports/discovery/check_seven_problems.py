import pandas as pd
import numpy as np

df_train = pd.read_csv('data/train.csv')
df_later = pd.read_csv('data/later.csv')
df_holdout = pd.read_csv('data/holdout_features.csv')

print("--- 1. LEAKING COLUMN CHECK ---")
train_cols = set(df_train.columns)
holdout_cols = set(df_holdout.columns)
diff = train_cols - holdout_cols
print(f"Columns in train but not holdout: {diff}")
# Check correlations with energy_kwh
for col in df_train.select_dtypes(include=[np.number]).columns:
    corr = df_train[col].corr(df_train['energy_kwh'])
    print(f"Correlation of {col} with energy_kwh: {corr:.4f}")

print("\n--- 2. UNIT MIXUP CHECK ---")
for col in ['panel_area_m2', 'sunshine_hours', 'temp_c', 'dust_days', 'panel_age_yr', 'cloud_cover_pct']:
    print(f"\nFeature: {col} by area:")
    grp = df_train.groupby('area')[col].agg(['min', 'mean', 'median', 'max'])
    print(grp)

print("\n--- 3. SENTINEL VALUES CHECK ---")
for col in df_train.select_dtypes(include=[np.number]).columns:
    for val in [-1, -999, 999, 9999]:
        cnt = (df_train[col] == val).sum()
        if cnt > 0:
            print(f"Found sentinel {val} in column '{col}': {cnt} occurrences")

print("\n--- 4. DUPLICATES CHECK ---")
dup_count = df_train.duplicated().sum()
print(f"df_train.duplicated().sum(): {dup_count}")

print("\n--- 5. STUCK SENSOR CHECK ---")
# Sort by date and check for long runs of constant values in numerical sensor readings
df_sorted = df_train.sort_values('date').copy()
sensor_cols = ['sunshine_hours', 'temp_c', 'dust_days', 'cloud_cover_pct']
for col in sensor_cols:
    # Look for consecutive identical values
    # Notice multiple readings on the same date might exist, so check by date (e.g. daily average or daily constant)
    # or consecutive rows
    df_sorted['diff'] = (df_sorted[col] != df_sorted[col].shift()).cumsum()
    run_lengths = df_sorted.groupby(['diff', col])['date'].agg(['count', 'min', 'max'])
    longest_runs = run_lengths.sort_values('count', ascending=False).head(5)
    print(f"\nLongest consecutive row runs for {col}:")
    print(longest_runs)

# Also check daily mean or unique value per date:
for col in sensor_cols:
    daily = df_sorted.groupby('date')[col].agg(['nunique', 'min', 'max', 'count'])
    # check if min == max (all records on that day have same value) for consecutive days
    daily['constant'] = daily['min'] == daily['max']
    # find consecutive dates where daily['min'] is constant
    daily['val'] = daily['min']
    daily['val_change'] = (daily['val'] != daily['val'].shift()) | (~daily['constant'])
    daily['grp'] = daily['val_change'].cumsum()
    runs = daily[daily['constant']].groupby(['grp', 'val']).agg(start_date=('min', 'index'), end_date=('max', 'index'), num_days=('count', 'count'))
    # wait, agg on index
    runs = daily[daily['constant']].reset_index().groupby(['grp', 'val'])['date'].agg(['count', 'min', 'max']).sort_values('count', ascending=False)
    if not runs.empty and runs.iloc[0]['count'] > 3:
        print(f"\nDaily constant runs for {col}:")
        print(runs.head(5))

print("\n--- 6. TARGET TYPOS CHECK ---")
sorted_targets = df_train['energy_kwh'].sort_values()
print("Top 15 energy_kwh values:")
print(sorted_targets.tail(15).values)
print("Bottom 15 energy_kwh values:")
print(sorted_targets.head(15).values)
# Check if any value is ~10x
print("Values > 100:", (df_train['energy_kwh'] > 100).sum())
print("Values > 80:", (df_train['energy_kwh'] > 80).sum())

print("\n--- 7. SPELLING VARIANTS CHECK ---")
for col in ['roof_type', 'area']:
    print(f"Col {col} unique in train ({df_train[col].nunique()}): {df_train[col].unique()}")
    print(f"Col {col} unique in later ({df_later[col].nunique()}): {df_later[col].unique()}")
    cleaned = df_train[col].astype(str).str.strip().str.lower().str.replace('.', '', regex=False)
    print(f"Cleaned {col} unique ({cleaned.nunique()}): {cleaned.unique()}")
