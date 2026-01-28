import pandas as pd
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report
from xgboost import XGBClassifier

DATA_PATH = "../data/IIoT_Malware_Timeseries_Dataset.csv"
MODEL_DIR = "models"
MODEL_PATH = os.path.join(MODEL_DIR, "xgb_model.pkl")

os.makedirs(MODEL_DIR, exist_ok=True)

print("Loading dataset...")
df = pd.read_csv(DATA_PATH)
print("Dataset shape:", df.shape)

if "Label" not in df.columns:
    raise ValueError("Label column not found")

y = df["Label"].astype(str).str.lower().apply(lambda x: 0 if x == "benign" else 1)
X = df.drop(columns=["Label"], errors="ignore")

cat_cols = X.select_dtypes(include=["object"]).columns
num_cols = X.select_dtypes(exclude=["object"]).columns

preprocess = ColumnTransformer([
    ("num", StandardScaler(), num_cols),
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols)
])

model = XGBClassifier(
    n_estimators=200,
    max_depth=6,
    learning_rate=0.1,
    eval_metric="logloss",
    random_state=42
)

pipeline = Pipeline([
    ("prep", preprocess),
    ("model", model)
])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

print("Training XGBoost model...")
pipeline.fit(X_train, y_train)

print("Evaluating model...")
pred = pipeline.predict(X_test)
print(classification_report(y_test, pred))

joblib.dump(pipeline, MODEL_PATH)
print("✅ Model saved to:", MODEL_PATH)
