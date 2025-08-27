import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import classification_report
import shap

# Step 1: Load the dataset
df = pd.read_csv("hse_2021_rq2_binary.csv")

# Step 2: Select target and predictors
target = 'target_ghqhappy_binary'
features = [
    'onlinegam', 'thcouse1', 'thcouse2', 'thcouse3', 'thcouse4', 'thcouse5',
    'thcouse7', 'thcouse8', 'thcouse9', 'thcouse11', 'nicuse7d', 'eciguse2_19',
    'sex', 'payager', 'topqual3', 'wrkcliev', 'tenureb'
]

X = df[features]
y = df[target]

# Step 3: Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, test_size=0.2, random_state=42)

# Step 4: Train HistGradientBoostingClassifier (handles NaNs natively)
model = HistGradientBoostingClassifier(class_weight='balanced')
model.fit(X_train, y_train)

# Step 5: Evaluate model
y_pred = model.predict(X_test)
print("\n📊 Classification Report:")
print(classification_report(y_test, y_pred))

# Step 6: SHAP interpretation (for tree-based models)
explainer = shap.Explainer(model, X_test)
shap_values = explainer(X_test)

print("\n✅ SHAP summary plot loading (use in notebook environment if needed)...")
shap.summary_plot(shap_values, X_test)
