import pandas as pd
import numpy as np

df_train = pd.read_csv('data/train.csv')
df_later = pd.read_csv('data/later.csv')
df_holdout = pd.read_csv('data/holdout_features.csv')

print("--- 5. STUCK SENSOR CHECK ---")
# Check if any sensor was stuck for a continuous period
# In train.csv, multiple rooftops report daily. Let's inspect by rooftop (record_id or area) or overall:
# Does a rooftop have repeated identical readings?
# Let's check consecutive dates for any sensor column across records or per rooftop
# Let's check each numeric column to see if any value is repeated identically for many consecutive days.
df_sorted = df_train.sort_values('date').copy()
sensor_cols = ['sunshine_hours', 'temp_c', 'dust_days', 'panel_age_yr', 'cloud_cover_pct']

for col in sensor_cols:
    # Check if a single value repeats day after day
    # Let's see the distribution of unique values per day:
    daily_uniques = df_sorted.groupby('date')[col].nunique()
    daily_vals = df_sorted.groupby('date')[col].unique()
    # Check if there is any date range where the sensor value was constant
    # Let's also check if all rows on date d have the exact same value
    single_val_days = daily_uniques[daily_uniques == 1]
    if len(single_val_days) > 0:
        print(f"Col {col} has single unique value on {len(single_val_days)} days")
        # Check consecutive dates
        dates = pd.to_datetime(single_val_days.index)
        # find streaks
        diffs = (dates.to_series().diff().dt.days != 1).cumsum()
        for g, dts in dates.to_series().groupby(diffs):
            if len(dts) > 3:
                val = df_sorted[df_sorted['date'] == str(dts.iloc[0].date())][col].iloc[0]
                print(f"  Streak in {col}: {len(dts)} days from {dts.iloc[0].date()} to {dts.iloc[-1].date()}, value={val}")

# Also check whether any sensor column has any constant reading for > 10 consecutive rows when sorted by date
print("\nChecking consecutive rows across dataset sorted by date:")
for col in sensor_cols:
    s = df_sorted[col]
    runs = (s != s.shift()).cumsum()
    counts = df_sorted.groupby(runs).agg(cnt=(col, 'count'), val=(col, 'first'), start_date=('date', 'first'), end_date=('date', 'last'))
    big_runs = counts[counts['cnt'] >= 5]
    if len(big_runs) > 0:
        print(f"Runs >= 5 rows in {col}:")
        print(big_runs)

print("\n--- 6. TARGET TYPOS CHECK ---")
sorted_targets = df_train['energy_kwh'].sort_values()
print("Top 15 energy_kwh values:")
print(sorted_targets.tail(15).to_dict())
print("Bottom 15 energy_kwh values:")
print(sorted_targets.head(15).to_dict())

# Check ratio of max / 75th percentile
print("Target summary:")
print(df_train['energy_kwh'].describe())

print("\n--- 7. SPELLING VARIANTS CHECK ---")
for col in ['roof_type', 'area']:
    print(f"Col '{col}' unique in train ({df_train[col].nunique()}):")
    print(df_train[col].value_counts())
    print(f"Col '{col}' unique in later ({df_later[col].nunique()}):")
    print(df_later[col].value_counts())
