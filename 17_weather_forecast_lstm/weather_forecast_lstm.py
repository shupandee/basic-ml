# Weather forecasting (next-day temperature) with an LSTM
# Data: Daily minimum temperatures in Melbourne, Australia, 1981-1990 (3650 days),
#       source: Australian Bureau of Meteorology, public copy at
#       https://raw.githubusercontent.com/jbrownlee/Datasets/master/daily-min-temperatures.csv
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
os.makedirs("outputs", exist_ok=True)
URL = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/daily-min-temperatures.csv"
path = "data/daily-min-temperatures.csv" if os.path.exists("data/daily-min-temperatures.csv") else URL
df = pd.read_csv(path, parse_dates=["Date"])
temp = df["Temp"].values.astype("float32").reshape(-1, 1)
print("Days:", len(temp), " from", df["Date"].iloc[0].date(), "to", df["Date"].iloc[-1].date())

split = int(0.8 * len(temp))              # first 8 years train, last 2 years test
scaler = MinMaxScaler(); scaler.fit(temp[:split])
scaled = scaler.transform(temp)

WINDOW = 7                                 # previous 7 days -> next day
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
    tf.keras.layers.LSTM(32),
    tf.keras.layers.Dense(1),
])
model.compile(optimizer="adam", loss="mse", metrics=["mae"])
model.summary()
history = model.fit(X_train, y_train, epochs=30, batch_size=32, validation_split=0.1, verbose=0)
print(f"Final train loss = {history.history['loss'][-1]:.5f}, val loss = {history.history['val_loss'][-1]:.5f}")

pred = scaler.inverse_transform(model.predict(X_test, verbose=0)).ravel()
actual = scaler.inverse_transform(y_test.reshape(-1, 1)).ravel()
mae = np.mean(np.abs(pred - actual)); rmse = np.sqrt(np.mean((pred - actual) ** 2))
print(f"\nTest MAE  = {mae:.3f} °C")
print(f"Test RMSE = {rmse:.3f} °C")
naive = temp[split - 1:-1, 0][-len(actual):]
print(f"Naive baseline (yesterday's temp) RMSE = {np.sqrt(np.mean((naive - actual) ** 2)):.3f} °C")

# Forecast the day after the last recorded date
last7 = scaled[-WINDOW:].reshape(1, WINDOW, 1)
nxt = scaler.inverse_transform(model.predict(last7, verbose=0))[0, 0]
print("Last 7 days:", [round(float(v), 1) for v in temp[-WINDOW:, 0]])
print(f"Predicted temperature for next day (1991-01-01): {nxt:.2f} °C")

dates = df["Date"].iloc[-len(actual):]
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
ax[0].plot(dates, actual, label="Actual", lw=0.8); ax[0].plot(dates, pred, label="Predicted (LSTM)", lw=0.8)
ax[0].set_title("Daily min temperature - test period"); ax[0].set_ylabel("°C"); ax[0].legend()
ax[0].tick_params(axis="x", rotation=30)
ax[1].plot(history.history["loss"], label="train"); ax[1].plot(history.history["val_loss"], label="val")
ax[1].set_title("MSE loss"); ax[1].legend()
plt.tight_layout(); plt.savefig("outputs/p17_weather.png", dpi=110)
