import json
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

DATA_PATH = "../data/IIoT_Malware_Timeseries_Dataset.csv"
FEATURES_PATH = "models/feature_columns.json"

# -----------------------
# Load feature columns (36)
# -----------------------
with open(FEATURES_PATH, "r") as f:
    FEATURE_COLUMNS = json.load(f)

df = pd.read_csv(DATA_PATH)

if "Label" not in df.columns:
    raise ValueError("Label column not found in dataset")

y = df["Label"].copy()
X = df.drop(columns=["Label"]).copy()

# -----------------------
# Timestamp handling
# -----------------------
if "Timestamp" in X.columns:
    X["Timestamp"] = pd.to_datetime(X["Timestamp"], errors="coerce")
    X["Timestamp"] = pd.to_numeric(X["Timestamp"].astype("int64", errors="ignore"), errors="coerce").fillna(0)

# Encode object cols
for col in X.select_dtypes(include=["object"]).columns:
    X[col] = X[col].astype(str).astype("category").cat.codes

X = X.apply(pd.to_numeric, errors="coerce").fillna(0).astype(float)

# ✅ Ensure SAME feature order and SAME feature count
X = X[FEATURE_COLUMNS]

# -----------------------
# Binary label for LSTM (0/1)
# if your label is multi-class, convert to binary attack vs normal
# Here we assume: 0 = normal, >0 = attack
y_bin = (y.astype(int) > 0).astype(int)

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y_bin, test_size=0.2, random_state=42, stratify=y_bin
)

# Scale (fit on train only)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Reshape for LSTM: (samples, timesteps=1, features)
X_train_lstm = X_train_scaled.reshape((X_train_scaled.shape[0], 1, X_train_scaled.shape[1]))
X_test_lstm = X_test_scaled.reshape((X_test_scaled.shape[0], 1, X_test_scaled.shape[1]))

# -----------------------
# Build LSTM model
# -----------------------
model = Sequential([
    LSTM(64, input_shape=(1, X_train_scaled.shape[1])),
    Dropout(0.2),
    Dense(32, activation="relu"),
    Dense(1, activation="sigmoid")
])

model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])

early_stop = EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)

print("Training LSTM...")
model.fit(
    X_train_lstm, y_train,
    validation_split=0.2,
    epochs=10,
    batch_size=64,
    callbacks=[early_stop],
    verbose=1
)

# Save model + scaler
model.save("models/lstm_model.h5")
joblib.dump(scaler, "models/lstm_scaler.pkl")

print("Saved models/lstm_model.h5")
print("Saved models/lstm_scaler.pkl")
print("Feature count used:", X_train_scaled.shape[1])
