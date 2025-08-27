import pandas as pd  

# Load the RQ2 dataset
df = pd.read_csv("hse_2021_rq2.csv")

# Create binary classification target:
# 0 = good mental health (1 or 2), 1 = poor mental health (3 or 4)
df['target_ghqhappy_binary'] = df['ghqhappy2'].apply(lambda x: 0 if x in [1, 2] else 1)

# Save updated dataset
df.to_csv("hse_2021_rq2_binary.csv", index=False)

# Print target distribution
print("\n Binary target created and saved as 'hse_2021_rq2_binary.csv'")
print("Target class distribution:")
print(df['target_ghqhappy_binary'].value_counts())
