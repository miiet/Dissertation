import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
import joblib

# -------------------------------
# 0) Paths
# -------------------------------
from pathlib import Path

# Use forward slashes — works everywhere, even on Windows
P_SAVED = Path("C:/Users/hp/Documents/HSE_Data_Cleaning/hse_2021_with_digital_health_engagement.csv")
P_RAW   = Path("C:/Users/hp/Documents/HSE_Data_Cleaning/hse_2021_eul_v1.csv")

  # only used if we must rebuild target

# -------------------------------
# 1) Load dataset (+ safety rebuild if needed)
# -------------------------------
if P_SAVED.exists():
    df = pd.read_csv(P_SAVED, low_memory=False)
else:
    df = pd.read_csv(P_RAW, low_memory=False)
    need = [c for c in ["WMAdvT201","WMAdvT202","WMNxt201","WMNxt202"] if c in df.columns]
    if not need:
        raise RuntimeError("Cannot rebuild target: expected WM* columns not found.")
    df["digital_health_engagement"] = (df[need] == 1).any(axis=1).astype(int)

# lock target
TARGET_COL = "digital_health_engagement"
if TARGET_COL not in df.columns:
    raise RuntimeError("Target column missing.")
df[TARGET_COL] = df[TARGET_COL].fillna(0).astype(int)

# -------------------------------
# 2) Feature selection (transparent, editable)
# -------------------------------
# Positive signals (include if any match)
include_kw = [
    # demographics / SES
    "age","sex","male","female","gender","marit","partner","couple",
    "educ","qual","degree","gcse","a_level","school","college",
    "inc","income","earn","benefit","depriv","imd","ses","nssec","social_grade",
    "wrk","work","employ","job","occup","hours","ftpt","unemploy","inactive",
    "tenure","housing","house","rent","mortgage","owned","rooms","overcrowd",
    "hh","household","children","kids","depen","adult","carer",
    "ethnic","ethnicity","country","born","language","english","migrant",
    "region","area","urban","rural","govoff","nhsregion",
    # access / tech / digital readiness
    "internet","online","broadband","computer","smart","phone","mobile","tablet",
    "web","website","app","tracker","portal","digital","device","email",
    # health status / general functioning (as controls)
    "srh","genhealth","health","ill","long","limiting","disab","ghq","anxiety","depress",
    "bmi","height","weight","phys","activity","exercise","sleep","diet","fruit","veg"
]

# Negative signals (exclude if any match)
exclude_kw = [
    # avoid target leakage: all Weight Management block that starts WM*
    "wm",        # (lowercased match) excludes WMAdv*, WMNxt*, WMCrnt*, WMOthr*, etc.
    # exclude smoking/vaping domain by default (out of scope for RQ1)
    "smok","cig","tobac","vape","nicotine","ecig",
    # GP visit items (optional; set to "" if you want them)
    " gp", "gp_", "gp-", "gp " , "_gp",
    # survey weights / design vars
    "weight","wt_","wtint","wti","psu","strata",
    # identifiers / timing
    "id","serial","case","qnum","interview","date","time"
]

def match_any(name, keywords):
    s = f" {name.lower()} "
    return any(kw in s for kw in keywords)

candidate = []
for c in df.columns:
    if c == TARGET_COL: 
        continue
    if match_any(c, include_kw) and not match_any(c, exclude_kw):
        candidate.append(c)

candidate = sorted(set(candidate))

# Optional: hard include or hard exclude adjustments (edit if needed)
HARD_INCLUDE = []  # e.g., ["age80g", "sex"]
HARD_EXCLUDE = []  # e.g., ["bmi_missingflag"]
candidate = sorted((set(candidate) | set(HARD_INCLUDE)) - set(HARD_EXCLUDE))

print(f"Candidate features selected: {len(candidate)}")
print(candidate[:30])

# -------------------------------
# 3) Quick pruning on missingness
# -------------------------------
# Drop columns with too much missingness (edit threshold if desired)
max_missing = 0.40
keep = []
for c in candidate:
    m = df[c].isna().mean()
    if m <= max_missing:
        keep.append(c)
    # else drop silently

X_raw = df[keep].copy()
y = df[TARGET_COL].copy()

print(f"Kept {len(keep)} features after missingness filter (<= {max_missing*100:.0f}% missing).")

# -------------------------------
# 4) Split numeric vs categorical
# -------------------------------
num_cols = [c for c in X_raw.columns if pd.api.types.is_numeric_dtype(X_raw[c])]
cat_cols = [c for c in X_raw.columns if c not in num_cols]

# -------------------------------
# 5) Pipelines
# -------------------------------
num_pipe = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median"))
])

cat_pipe = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
])

preprocess = ColumnTransformer(
    transformers=[
        ("num", num_pipe, num_cols),
        ("cat", cat_pipe, cat_cols),
    ],
    remainder="drop",
    verbose_feature_names_out=False
)

# -------------------------------
# 6) Train/Test split
# -------------------------------
X_train_raw, X_test_raw, y_train, y_test = train_test_split(
    X_raw, y, test_size=0.2, random_state=42, stratify=y
)

# Fit the preprocessor to TRAIN only, then transform both
X_train = preprocess.fit_transform(X_train_raw)
X_test  = preprocess.transform(X_test_raw)

# Extract final feature names after one-hot
oh = preprocess.named_transformers_["cat"].named_steps["onehot"]
oh_features = list(oh.get_feature_names_out(cat_cols)) if len(cat_cols) else []
final_feature_names = list(num_cols) + oh_features

print(f"Final ML feature count: {len(final_feature_names)}")

# -------------------------------
# 7) Save ML-ready artifacts
# -------------------------------
OUT_DIR = Path("C:/Users/hp/Documents/HSE_Data_Cleaning/ml_ready")

OUT_DIR.mkdir(parents=True, exist_ok=True)

pd.DataFrame(X_train, columns=final_feature_names).to_csv(OUT_DIR / "X_train.csv", index=False)
pd.DataFrame(X_test,  columns=final_feature_names).to_csv(OUT_DIR / "X_test.csv",  index=False)
pd.Series(y_train, name=TARGET_COL).to_csv(OUT_DIR / "y_train.csv", index=False)
pd.Series(y_test,  name=TARGET_COL).to_csv(OUT_DIR / "y_test.csv",  index=False)

with open(OUT_DIR / "feature_manifest.txt", "w") as f:
    f.write("# Original candidate features kept (pre one-hot):\n")
    for c in keep:
        f.write(f"{c}\n")
    f.write("\n# Final feature columns after one-hot:\n")
    for c in final_feature_names:
        f.write(f"{c}\n")

# Save the fitted preprocessor for reuse in GBM/LightGBM pipelines
joblib.dump(preprocess, OUT_DIR / "preprocess.joblib")

print("Saved files to /mnt/data/ml_ready:")
print(" - X_train.csv, X_test.csv, y_train.csv, y_test.csv")
print(" - feature_manifest.txt")
print(" - preprocess.joblib")
