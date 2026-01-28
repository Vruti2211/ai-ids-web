import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.metrics import classification_report
import joblib
import os

# Load dataset
DATA_PATH = "../data/IIoT_Malware_Timeseries_Dataset.csv"
df = pd.read_csv(DATA_PATH)

print("Dataset loaded:", df.shape)

# Target column (adjust if different)
target = df.columns[-1]

X = df.drop(columns=[target])
y = df[target]

# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Reshape for LSTM (samples, timesteps, features)
X_lstm = X_scaled.reshape((X_scaled.shape[0], 1, X_scaled.shape[1]))

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X_lstm, y, test_size=0.2, random_state=42
)

# Build LSTM model
model = Sequential([
    LSTM(64, return_sequences=True, input_shape=(1, X_lstm.shape[2])),
    Dropout(0.3),
    LSTM(32),
    Dropout(0.3),
    Dense(1, activation="sigmoid")
])

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

# Train
early_stop = EarlyStopping(monitor="val_loss", patience=3)

print("Training LSTM model...")
model.fit(
    X_train, y_train,
    validation_split=0.2,
    epochs=10,
    batch_size=64,
    callbacks=[early_stop],
    verbose=1
)

# Evaluate
y_pred = (model.predict(X_test) > 0.5).astype(int)

print("\nLSTM Evaluation:")
print(classification_report(y_test, y_pred))

# Save model & scaler
os.makedirs("models", exist_ok=True)
model.save("models/lstm_model.h5")
joblib.dump(scaler, "models/lstm_scaler.pkl")

print("LSTM model saved to models/lstm_model.h5")
