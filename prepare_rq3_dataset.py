import pandas as pd

# Load cleaned dataset
df = pd.read_csv("hse_2021_cleaned.csv")

# Check column groups by keywords
for keyword in ['ehealth', 'stop', 'barrier', 'educ', 'qual', 'income', 'wrk', 'tenure', 'age', 'ethnic', 'sex']:
    matches = [col for col in df.columns if keyword in col]
    print(f"\n🔎 Columns with '{keyword}':\n", matches)
for keyword in ['digital', 'app', 'online', 'internet', 'web', 'tool', 'portal', 'use', 'tech', 'trust']:
    matches = [col for col in df.columns if keyword in col]
    print(f"\n🔎 Columns with '{keyword}':\n", matches)
