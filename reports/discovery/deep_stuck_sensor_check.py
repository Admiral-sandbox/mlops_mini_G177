import pandas as pd
import numpy as np

df_train = pd.read_csv('data/train.csv')
df_sorted = df_train.sort_values('date').reset_index(drop=True)

print("Checking for stuck sensor in any column...")
# Definition from handbook:
# "stuck_sensor: A device kept sending the same reading for a few weeks. Sort by date. One column shows the same value on every row for a long run of days. Give the first and last date of the run."
# "One column shows the same value on every row for a long run of days."

for col in ['panel_area_m2', 'sunshine_hours', 'temp_c', 'dust_days', 'panel_age_yr', 'cloud_cover_pct']:
    # Let's inspect unique values per day:
    daily = df_sorted.groupby('date')[col].agg(['min', 'max', 'count', 'nunique'])
    # Are there days where min == max (all rows on that day have the exact same reading)?
    constant_days = daily[daily['min'] == daily['max']]
    print(f"Col {col}: {len(constant_days)} days with identical values across all records on that date.")
    if len(constant_days) > 1:
        # Check if consecutive dates have the SAME constant value
        constant_days = constant_days.copy()
        constant_days['val'] = constant_days['min']
        constant_days['prev_val'] = constant_days['val'].shift(1)
        constant_days['same_as_prev'] = constant_days['val'] == constant_days['prev_val']
        # check consecutive dates
        dates = pd.to_datetime(constant_days.index)
        consec = (dates.to_series().diff().dt.days == 1) & (constant_days['same_as_prev'])
        print(f"Consecutive days with identical constant value in {col}: {consec.sum()}")

# What about within any area?
for area in df_train['area'].unique():
    df_area = df_train[df_train['area'] == area].sort_values('date').reset_index(drop=True)
    for col in ['sunshine_hours', 'temp_c', 'dust_days', 'cloud_cover_pct']:
        # check if value is constant for multiple consecutive dates
        daily_area = df_area.groupby('date')[col].agg(['min', 'max', 'nunique'])
        const = daily_area[daily_area['nunique'] == 1]
        if len(const) > 5:
            print(f"Area {area}, Col {col} has {len(const)} constant days")

# Let's check max streak of identical values in consecutive rows when sorted by date:
for col in ['sunshine_hours', 'temp_c', 'dust_days', 'cloud_cover_pct', 'panel_area_m2', 'panel_age_yr']:
    s = df_sorted[col]
    streak = (s == s.shift()).astype(int)
    max_streak = 0
    cur_streak = 0
    for v in streak:
        if v == 1:
            cur_streak += 1
            max_streak = max(max_streak, cur_streak)
        else:
            cur_streak = 0
    print(f"Col {col}: max consecutive rows with identical value = {max_streak}")

