import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from sklearn.model_selection import train_test_split
from sklearn.ensemble import HistGradientBoostingClassifier
import shap

# Apply professional seaborn style
sns.set(style='whitegrid', font_scale=1.1, rc={'figure.figsize': (8, 5)})

# Load dataset
df = pd.read_csv("hse_2021_rq2_binary.csv")

# Define features and target
features = [
    'onlinegam', 'thcouse1', 'thcouse2', 'thcouse3', 'thcouse4', 'thcouse5',
    'thcouse7', 'thcouse8', 'thcouse9', 'thcouse11', 'nicuse7d', 'eciguse2_19',
    'sex', 'payager', 'topqual3', 'wrkcliev', 'tenureb'
]
target = 'target_ghqhappy_binary'

X = df[features]
y = df[target]

# Split into train/test
X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, random_state=42)

# Train model with class balancing
model = HistGradientBoostingClassifier(class_weight='balanced')
model.fit(X_train, y_train)

# -----------------------------
# 1. Confusion Matrix
# -----------------------------
y_pred = model.predict(X_test)
cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=model.classes_)

fig, ax = plt.subplots(figsize=(6, 4))
disp.plot(cmap="Purples", ax=ax, colorbar=False)
plt.title("Confusion Matrix (Balanced Model)", fontsize=14)
plt.tight_layout()
plt.savefig("confusion_matrix_balanced.png")
plt.close()

# -----------------------------
# 2. Class Distribution
# -----------------------------
plt.figure(figsize=(6, 4))
sns.countplot(x=y, palette='pastel')
plt.title("Distribution of Mental Health Classes", fontsize=14)
plt.xlabel("Mental Health Class (0 = Good, 1 = Poor)")
plt.ylabel("Number of Respondents")
plt.tight_layout()
plt.savefig("target_class_distribution.png")
plt.close()

# -----------------------------
# 3. SHAP Summary Plot
# -----------------------------
explainer = shap.Explainer(model, X_test)
shap_values = explainer(X_test)

# Save SHAP summary plot without displaying
shap.summary_plot(shap_values, X_test, show=False, plot_size=(10,6))
plt.title("SHAP Summary Plot – Balanced Model", fontsize=14)
plt.tight_layout()
plt.savefig("shap_summary_balanced.png")
plt.close()

# -----------------------------
# 4. SHAP Feature Importance (Bar Plot)
# -----------------------------
shap_abs = np.abs(shap_values.values).mean(axis=0)
importance_df = pd.DataFrame({'feature': X_test.columns, 'importance': shap_abs})
importance_df.sort_values(by='importance', ascending=True, inplace=True)

plt.figure(figsize=(8, 6))
sns.barplot(x='importance', y='feature', data=importance_df, palette='crest')
plt.title("Mean SHAP Feature Importance (Balanced Model)", fontsize=14)
plt.xlabel("Mean Absolute SHAP Value")
plt.ylabel("Feature")
plt.tight_layout()
plt.savefig("shap_importance_balanced.png")
plt.close()

print(" All modern visuals saved successfully!")
