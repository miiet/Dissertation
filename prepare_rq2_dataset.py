import pandas as pd

# Load master cleaned dataset
df = pd.read_csv("hse_2021_cleaned.csv")

# Select relevant columns for RQ2
rq2_columns = [
    'ghquse2', 'ghqhappy2', 'useful',   # Targets
    'onlinegam', 'thcouse1', 'thcouse2', 'thcouse3', 'thcouse4', 'thcouse5',
    'thcouse7', 'thcouse8', 'thcouse9', 'thcouse11', 'nicuse7d', 'eciguse2_19',
    'sex', 'payager', 'topqual3', 'wrkcliev', 'tenureb'
]

# Filter dataset
rq2_df = df[rq2_columns].copy()

# Drop rows with any missing values
# Only drop rows where GHQ targets are missing
rq2_df = rq2_df[rq2_df[['ghquse2', 'ghqhappy2', 'useful']].notnull().all(axis=1)]

print("After keeping rows with GHQ targets:")
print("Shape:", rq2_df.shape)

# Save again
rq2_df.to_csv("hse_2021_rq2.csv", index=False)


# Save RQ2-specific dataset
rq2_df.to_csv("hse_2021_rq2.csv", index=False)

print("✅ RQ2 dataset prepared and saved as 'hse_2021_rq2.csv'")
print("Final shape:", rq2_df.shape)

import pandas as pd

df = pd.read_csv("hse_2021_rq2.csv")

# Check value counts for target GHQ variable
print(df['ghqhappy2'].value_counts(dropna=False))

# Optional: show all unique values in all GHQ targets
print("\nUnique values:")
print("ghqhappy2:", df['ghqhappy2'].unique())
print("ghquse2:", df['ghquse2'].unique())
print("useful:", df['useful'].unique())
