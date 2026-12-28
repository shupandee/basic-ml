# Stock price prediction (next-day close) with a SimpleRNN
# Data: Apple Inc. (AAPL) daily closing prices 2015-01-01 to 2024-12-31 from Yahoo Finance
#       (downloaded with the free `yfinance` package, no API key; cached to data/AAPL.csv).
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.preprocessing import MinMaxScaler
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

np.random.seed(42); tf.random.set_seed(42)
os.makedirs("outputs", exist_ok=True); os.makedirs("data", exist_ok=True)
CSV = "data/AAPL.csv"
if not os.path.exists(CSV):
    import yfinance as yf
    df = yf.download("AAPL", start="2015-01-01", end="2024-12-31", progress=False, auto_adjust=True)
    df.columns = [c[0] if isinstance(c, tuple) else c for c in df.columns]
    df[["Close"]].to_csv(CSV)
df = pd.read_csv(CSV, index_col=0, parse_dates=True)
close = df["Close"].values.reshape(-1, 1)
print("Days of data:", len(close), " from", df.index[0].date(), "to", df.index[-1].date())

# Chronological split: first 80% train, last 20% test
split = int(0.8 * len(close))
scaler = MinMaxScaler()
scaler.fit(close[:split])                 # fit on training period only
scaled = scaler.transform(close)

WINDOW = 10                                # previous 10 days -> next day
def make_seq(data, start, end):
    X, y = [], []
    for i in range(max(start, WINDOW), end):
        X.append(data[i - WINDOW:i, 0]); y.append(data[i, 0])
    return np.array(X).reshape(-1, WINDOW, 1), np.array(y)
X_train, y_train = make_seq(scaled, 0, split)
X_test, y_test = make_seq(scaled, split, len(scaled))
print("X_train:", X_train.shape, " X_test:", X_test.shape)

model = tf.keras.Sequential([
    tf.keras.Input(shape=(WINDOW, 1)),
    tf.keras.layers.SimpleRNN(50),
    tf.keras.layers.Dense(1),
])
model.compile(optimizer="adam", loss="mse")
model.summary()
history = model.fit(X_train, y_train, epochs=30, batch_size=32, validation_split=0.1, verbose=0)
print(f"Final train loss = {history.history['loss'][-1]:.6f}, val loss = {history.history['val_loss'][-1]:.6f}")

pred = scaler.inverse_transform(model.predict(X_test, verbose=0)).ravel()
actual = scaler.inverse_transform(y_test.reshape(-1, 1)).ravel()
mae = np.mean(np.abs(pred - actual)); rmse = np.sqrt(np.mean((pred - actual) ** 2))
print(f"\nTest MAE  = {mae:.3f} USD")
print(f"Test RMSE = {rmse:.3f} USD")
naive = close[split - 1:-1, 0][-len(actual):]           # baseline: tomorrow = today
print(f"Naive baseline (yesterday's close) RMSE = {np.sqrt(np.mean((naive - actual) ** 2)):.3f} USD")
print(f"Next-day prediction after last date: {pred[-1]:.2f} vs actual {actual[-1]:.2f}")

dates = df.index[-len(actual):]
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
ax[0].plot(dates, actual, label="Actual"); ax[0].plot(dates, pred, label="Predicted (RNN)")
ax[0].set_title("AAPL close - test period"); ax[0].set_ylabel("USD"); ax[0].legend()
ax[0].tick_params(axis="x", rotation=30)
ax[1].plot(history.history["loss"], label="train"); ax[1].plot(history.history["val_loss"], label="val")
ax[1].set_title("MSE loss"); ax[1].legend()
plt.tight_layout(); plt.savefig("outputs/p13_stock.png", dpi=110)
