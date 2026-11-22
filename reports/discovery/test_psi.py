import pandas as pd
import numpy as np

df_train = pd.read_csv('data/processed/train_cleaned.csv')
df_later = pd.read_csv('data/processed/later_cleaned.csv')

features = ['panel_area_m2', 'sunshine_hours', 'temp_c', 'dust_days', 'panel_age_yr', 'cloud_cover_pct']

print("--- Testing PSI Methods ---")

def calc_psi_quantiles(expected, actual, num_bins=10, epsilon=1e-4):
    # Quantiles based on expected
    percentiles = np.linspace(0, 100, num_bins + 1)
    bins = np.percentile(expected.dropna(), percentiles)
    # Ensure unique bins
    if len(np.unique(bins)) < num_bins + 1:
        # fallback to equal width
        bins = np.linspace(expected.min(), expected.max(), num_bins + 1)
    bins[0] = -np.inf
    bins[-1] = np.inf
    
    expected_counts, _ = np.histogram(expected.dropna(), bins=bins)
    actual_counts, _ = np.histogram(actual.dropna(), bins=bins)
    
    expected_pct = expected_counts / len(expected.dropna())
    actual_pct = actual_counts / len(actual.dropna())
    
    # Apply epsilon to avoid div by zero / log(0)
    expected_pct = np.where(expected_pct == 0, epsilon, expected_pct)
    actual_pct = np.where(actual_pct == 0, epsilon, actual_pct)
    
    psi = np.sum((actual_pct - expected_pct) * np.log(actual_pct / expected_pct))
    return psi

def calc_psi_equal_width(expected, actual, num_bins=10, epsilon=1e-4):
    min_val = min(expected.min(), actual.min())
    max_val = max(expected.max(), actual.max())
    bins = np.linspace(min_val, max_val, num_bins + 1)
    bins[0] = -np.inf
    bins[-1] = np.inf
    
    expected_counts, _ = np.histogram(expected.dropna(), bins=bins)
    actual_counts, _ = np.histogram(actual.dropna(), bins=bins)
    
    expected_pct = expected_counts / len(expected.dropna())
    actual_pct = actual_counts / len(actual.dropna())
    
    expected_pct = np.where(expected_pct == 0, epsilon, expected_pct)
    actual_pct = np.where(actual_pct == 0, epsilon, actual_pct)
    
    psi = np.sum((actual_pct - expected_pct) * np.log(actual_pct / expected_pct))
    return psi

print("Method 1 (Quantiles):")
for col in features:
    psi = calc_psi_quantiles(df_train[col], df_later[col])
    print(f"  {col}: {psi:.4f}")

print("\nMethod 2 (Equal-width reference bins):")
for col in features:
    psi = calc_psi_equal_width(df_train[col], df_later[col])
    print(f"  {col}: {psi:.4f}")
