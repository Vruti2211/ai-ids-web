import os
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import classification_report, accuracy_score
from xgboost import XGBClassifier

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

DATA_PATH = "../data/IIoT_Malware_Timeseries_Dataset.csv"
MODELS_DIR = "models"
os.makedirs(MODELS_DIR, exist_ok=True)

# -------------------------
# 1) Load dataset
# -------------------------
df = pd.read_csv(DATA_PATH)
print("Loaded:", df.shape)

# -------------------------
# 2) Decide LABEL column
#    (edit if your dataset uses different label name)
# -------------------------
possible_labels = ["Label", "label", "Attack", "attack", "Target", "target", "Class", "class"]
label_col = None
for c in possible_labels:
    if c in df.columns:
        label_col = c
        break

if label_col is None:
    # If not found, try last column
    label_col = df.columns[-1]
    print("⚠️ Label column not found by name. Using last column:", label_col)
else:
    print("✅ Using label column:", label_col)

y_raw = df[label_col].copy()
X = df.drop(columns=[label_col]).copy()

# -------------------------
# 3) Basic cleaning
# -------------------------
# Handle Timestamp if exists
for ts_name in ["Timestamp", "timestamp", "Time", "time"]:
    if ts_name in X.columns:
        X[ts_name] = pd.to_datetime(X[ts_name], errors="coerce")
        X[ts_name] = X[ts_name].astype("int64") // 10**9  # seconds
        X[ts_name] = X[ts_name].fillna(0)

# Encode non-numeric columns
encoders = {}
for col in X.columns:
    if X[col].dtype == "object":
        le = LabelEncoder()
        X[col] = X[col].astype(str).fillna("NA")
        X[col] = le.fit_transform(X[col])
        encoders[col] = le

# Fill missing numeric values
X = X.replace([np.inf, -np.inf], np.nan)
X = X.fillna(0)

# Encode y
y_encoder = LabelEncoder()
y = y_encoder.fit_transform(y_raw.astype(str))

# Save feature columns for API alignment
feature_cols = list(X.columns)
with open(os.path.join(MODELS_DIR, "feature_columns.json"), "w", encoding="utf-8") as f:
    json.dump(feature_cols, f, indent=2)
joblib.dump(y_encoder, os.path.join(MODELS_DIR, "y_encoder.pkl"))

print("Feature count:", len(feature_cols))
print("Classes:", list(y_encoder.classes_))

# -------------------------
# 4) Train/Test split
# -------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# -------------------------
# 5) XGBoost model
# -------------------------
num_classes = len(np.unique(y))
if num_classes <= 2:
    xgb = XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.08,
        subsample=0.9,
        colsample_bytree=0.9,
        eval_metric="logloss",
        random_state=42
    )
else:
    xgb = XGBClassifier(
        n_estimators=400,
        max_depth=7,
        learning_rate=0.07,
        subsample=0.9,
        colsample_bytree=0.9,
        objective="multi:softprob",
        num_class=num_classes,
        eval_metric="mlogloss",
        random_state=42
    )

print("\nTraining XGBoost...")
xgb.fit(X_train, y_train)
pred_xgb = xgb.predict(X_test)
print("XGB Accuracy:", accuracy_score(y_test, pred_xgb))
print(classification_report(y_test, pred_xgb))

joblib.dump(xgb, os.path.join(MODELS_DIR, "xgb_model.pkl"))
print("✅ Saved models/xgb_model.pkl")

# -------------------------
# 6) LSTM model
#    (We scale and reshape to (samples, 1, features))
# -------------------------
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

joblib.dump(scaler, os.path.join(MODELS_DIR, "lstm_scaler.pkl"))
print("✅ Saved models/lstm_scaler.pkl")

X_train_lstm = X_train_s.reshape((X_train_s.shape[0], 1, X_train_s.shape[1]))
X_test_lstm = X_test_s.reshape((X_test_s.shape[0], 1, X_test_s.shape[1]))

print("\nTraining LSTM...")
model = Sequential()
model.add(LSTM(64, input_shape=(1, X_train_s.shape[1])))
model.add(Dropout(0.2))

if num_classes <= 2:
    model.add(Dense(1, activation="sigmoid"))
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    y_train_l = y_train
    y_test_l = y_test
else:
    model.add(Dense(num_classes, activation="softmax"))
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    y_train_l = y_train
    y_test_l = y_test

es = EarlyStopping(patience=3, restore_best_weights=True)

model.fit(
    X_train_lstm, y_train_l,
    validation_split=0.2,
    epochs=10,
    batch_size=128,
    callbacks=[es],
    verbose=1
)

loss, acc = model.evaluate(X_test_lstm, y_test_l, verbose=0)
print("LSTM Accuracy:", acc)

model.save(os.path.join(MODELS_DIR, "lstm_model.keras"))
print("✅ Saved models/lstm_model.keras")
