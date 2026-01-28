import json
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from xgboost import XGBClassifier

DATA_PATH = "../data/IIoT_Malware_Timeseries_Dataset.csv"

df = pd.read_csv(DATA_PATH)

if "Label" not in df.columns:
    raise ValueError("Label column not found in dataset")

y = df["Label"]
X = df.drop(columns=["Label"]).copy()

if "Timestamp" in X.columns:
    X["Timestamp"] = pd.to_datetime(X["Timestamp"], errors="coerce")
    X["Timestamp"] = pd.to_numeric(X["Timestamp"].astype("int64", errors="ignore"), errors="coerce").fillna(0)

for col in X.select_dtypes(include=["object"]).columns:
    X[col] = X[col].astype(str).astype("category").cat.codes

X = X.apply(pd.to_numeric, errors="coerce").fillna(0).astype(float)

FEATURE_COLUMNS = list(X.columns)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

from sklearn.utils.class_weight import compute_sample_weight

sample_weight = compute_sample_weight(class_weight="balanced", y=y_train)
model.fit(X_train, y_train, sample_weight=sample_weight)


model = XGBClassifier(
    n_estimators=200,
    max_depth=6,
    learning_rate=0.1,
    subsample=0.9,
    colsample_bytree=0.9,
    eval_metric="logloss",
    random_state=42
)

print("Training XGBoost...")
model.fit(X_train, y_train)

print("Testing...")
pred = model.predict(X_test)
print(classification_report(y_test, pred))

joblib.dump(model, "models/xgb_model.pkl")

with open("models/feature_columns.json", "w") as f:
    json.dump(FEATURE_COLUMNS, f)

print("Saved models/xgb_model.pkl")
print("Saved models/feature_columns.json")
print("Feature count:", len(FEATURE_COLUMNS))
