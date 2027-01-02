# SimpleRNN vs LSTM on the same time-series prediction problem
# Data: generated series of 2000 points = slow sine (period 200) + fast sine (period 25)
#       + slow trend + Gaussian noise.
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

np.random.seed(42); tf.random.set_seed(42)
os.makedirs("outputs", exist_ok=True)

# Generate time series
N = 2000
t = np.arange(N)
series = (np.sin(2 * np.pi * t / 200) + 0.5 * np.sin(2 * np.pi * t / 25)
          + 0.0005 * t + np.random.normal(0, 0.1, N)).astype("float32")
print("Series length:", N)

# Normalize with training statistics, build windows of 30 steps -> next value
WINDOW, split = 30, int(0.8 * N)
mean, std = series[:split].mean(), series[:split].std()
s = (series - mean) / std
def make_seq(data, start, end):
    X, y = [], []
    for i in range(max(start, WINDOW), end):
        X.append(data[i - WINDOW:i]); y.append(data[i])
    return np.array(X).reshape(-1, WINDOW, 1), np.array(y)
X_train, y_train = make_seq(s, 0, split)
X_test, y_test = make_seq(s, split, N)
print("X_train:", X_train.shape, " X_test:", X_test.shape)

def build(cell):
    """Same architecture for both: one recurrent layer of 32 units + Dense(1)."""
    tf.random.set_seed(42)
    m = tf.keras.Sequential([tf.keras.Input(shape=(WINDOW, 1)), cell(32), tf.keras.layers.Dense(1)],
                            name=cell.__name__)
    m.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="mse")
    return m

results, preds, hist = {}, {}, {}
for cell in [tf.keras.layers.SimpleRNN, tf.keras.layers.LSTM]:
    model = build(cell); model.summary()
    h = model.fit(X_train, y_train, epochs=30, batch_size=32, validation_split=0.1, verbose=0)
    p = model.predict(X_test, verbose=0).ravel() * std + mean      # back to original units
    a = y_test * std + mean
    results[cell.__name__] = {"MAE": np.mean(np.abs(p - a)), "RMSE": np.sqrt(np.mean((p - a) ** 2))}
    preds[cell.__name__], hist[cell.__name__] = p, h.history

actual = y_test * std + mean
table = pd.DataFrame(results).T
print("\nComparison on the same unseen test set:")
print(table.round(4).to_string())

fig, ax = plt.subplots(1, 3, figsize=(15, 4))
ax[0].plot(actual[:200], "k", label="Actual")
for k in preds:
    ax[0].plot(preds[k][:200], label=k, lw=1)
ax[0].set_title("Test predictions (first 200 steps)"); ax[0].legend()
for k in hist:
    ax[1].plot(hist[k]["val_loss"], label=f"{k} val"); ax[1].plot(hist[k]["loss"], "--", label=f"{k} train")
ax[1].set_yscale("log"); ax[1].set_title("Loss"); ax[1].legend(fontsize=7)
x = np.arange(2)
ax[2].bar(x - 0.2, table["MAE"], 0.4, label="MAE"); ax[2].bar(x + 0.2, table["RMSE"], 0.4, label="RMSE")
ax[2].set_xticks(x); ax[2].set_xticklabels(table.index); ax[2].set_title("Error comparison"); ax[2].legend()
plt.tight_layout(); plt.savefig("outputs/p18_compare.png", dpi=110)
