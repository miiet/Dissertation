import pandas as pd

# Load the dataset (adjust path if needed)
df = pd.read_csv('C:\\Users\\hp\\Downloads\\hse_2021_eul_v1.csv', low_memory=False)

# Basic inspection
print("Rows and columns:", df.shape)
print("\nColumn names (first 20):", df.columns[:20].tolist())
print("\nSample rows:\n", df.head(3))


# Step 1: Standardize column names
df.columns = (
    df.columns.str.strip()         # remove leading/trailing spaces
              .str.lower()         # lowercase
              .str.replace(' ', '_')
              .str.replace('[^0-9a-zA-Z_]', '', regex=True)  # remove special characters
)

# Step 2: Check for missing values
missing_summary = df.isin([-1, -9, 999, 9999, 99999]).sum().sort_values(ascending=False)
print("\nColumns with coded missing values (top 20):")
print(missing_summary[missing_summary > 0].head(20))

# Step 3: Get regular null counts
null_counts = df.isnull().sum()
print("\nColumns with actual NaN values (top 20):")
print(null_counts[null_counts > 0].sort_values(ascending=False).head(20))


import numpy as np

# Replace standard missing codes with NaN
missing_codes = [-1, -8, -9, 999, 9999, 99999]
df.replace(missing_codes, np.nan, inplace=True)

# Check again for missing values
total_missing = df.isnull().sum().sort_values(ascending=False)
print("\nTop 20 columns with most missing values (after cleaning):")
print(total_missing.head(20))

# Step 6a: Drop columns with 100% missing data
cols_all_missing = df.columns[df.isnull().sum() == len(df)]
print(f"\nDropping {len(cols_all_missing)} columns with 100% missing values...")
df.drop(columns=cols_all_missing, inplace=True)

# Step 6b: (Optional) Drop columns with >90% missing data
threshold = 0.9
cols_high_missing = df.columns[df.isnull().mean() > threshold]
print(f"Dropping {len(cols_high_missing)} columns with >90% missing values...")
df.drop(columns=cols_high_missing, inplace=True)

# Final shape check
print("\n✅ Final dataset shape after dropping high-missing columns:", df.shape)
df.to_csv("hse_2021_cleaned.csv", index=False)
print("📝 Cleaned dataset saved as 'hse_2021_cleaned.csv'")
