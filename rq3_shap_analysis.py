
# SHAP Analysis for CatBoost RQ3 Full Feature Model

import pandas as pd
import shap
import matplotlib.pyplot as plt
from catboost import CatBoostClassifier, Pool
from sklearn.model_selection import train_test_split

# Load data and recreate target
df = pd.read_csv("hse_2021_cleaned.csv")
df['barrier_target'] = df['docwhyyr'].notna().astype(int)

# Select full feature set
tool_use_cols = [col for col in df.columns if col.startswith("thcouse")]
support_cols = [col for col in df.columns if col.startswith("helpn")]
health_cols = [col for col in df.columns if "limit" in col.lower() or "disab" in col.lower()]
ses_edu_cols = [col for col in df.columns if any(key in col.lower() for key in ["income", "qual", "educ", "nssec", "tenure"])]
demo_cols = [col for col in df.columns if any(key in col.lower() for key in ["age", "sex", "ethnic", "ethgrp"])]

selected_features = list(set(tool_use_cols + support_cols + health_cols + ses_edu_cols + demo_cols))
X = df[selected_features].copy()
y = df['barrier_target']

# Detect categorical features
categorical_cols = [col for col in X.columns if X[col].dtype == 'object' or X[col].nunique() < 10]
for col in categorical_cols:
    X[col] = X[col].astype(str)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, test_size=0.2, random_state=42)

# Pool and model
train_pool = Pool(X_train, y_train, cat_features=categorical_cols)

model = CatBoostClassifier(
    iterations=94,
    depth=6,
    learning_rate=0.05,
    loss_function='Logloss',
    verbose=0,
    random_seed=42
)
model.fit(train_pool)

# Create SHAP explainer
explainer = shap.Explainer(model)
shap_values = explainer(X_train)

# SHAP summary plot (global explanation)
plt.figure()
shap.summary_plot(shap_values, X_train, show=False)
plt.tight_layout()
plt.savefig("shap_summary_plot.png")
plt.close()

# SHAP bar plot (average impact)
plt.figure()
shap.plots.bar(shap_values, show=False)
plt.tight_layout()
plt.savefig("shap_bar_plot.png")
plt.close()

# SHAP force plot for 1 example (optional for Jupyter)
# shap.plots.force(shap_values[0])

print(" SHAP plots saved: 'shap_summary_plot.png', 'shap_bar_plot.png'")
