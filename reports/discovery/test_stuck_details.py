import pandas as pd
import numpy as np

df_train = pd.read_csv('data/train.csv')

# Let's inspect stuck sensor more closely:
# "A device kept sending the same reading for a few weeks. Sort by date. One column shows the same value on every row for a long run of days. Give the first and last date of the run."
# "One column shows the same value on every row for a long run of days."
# Let's check for each column, on each date, what are the values?
df_sorted = df_train.sort_values('date').copy()

for col in ['panel_area_m2', 'sunshine_hours', 'temp_c', 'dust_days', 'panel_age_yr', 'cloud_cover_pct']:
    # Group by date, check if all values on that date are identical
    daily_stats = df_sorted.groupby('date')[col].agg(['min', 'max', 'count', 'nunique'])
    print(f"Col {col}: nunique == 1 on how many dates? {(daily_stats['nunique'] == 1).sum()} out of {len(daily_stats)}")
    # What are those dates?
    single_dates = daily_stats[daily_stats['nunique'] == 1]
    if len(single_dates) > 0:
        print(f"Dates for {col}:")
        print(single_dates)

# What if we sort by date and look at consecutive rows?
# Did any column have identical values across consecutive rows?
for col in ['panel_area_m2', 'sunshine_hours', 'temp_c', 'dust_days', 'panel_age_yr', 'cloud_cover_pct']:
    runs = (df_sorted[col] != df_sorted[col].shift()).cumsum()
    run_sizes = df_sorted.groupby(runs).agg(
        val=(col, 'first'),
        cnt=(col, 'count'),
        d_min=('date', 'min'),
        d_max=('date', 'max')
    )
    long_runs = run_sizes[run_sizes['cnt'] >= 4]
    if not long_runs.empty:
        print(f"Long runs in {col}:")
        print(long_runs)

# What if we group by area or rooftop?
# Does train.csv have a rooftop_id or is record_id unique?
print("record_id unique count:", df_train['record_id'].nunique(), "total rows:", len(df_train))
