# LSTM - predict the next number of a sequence
# Pattern: k, 2k, 3k, 4k -> 5k  e.g. 10,20,30,40 -> 50 ; 15,30,45,60 -> 75 ; 5,10,15,20 -> 25
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np
import tensorflow as tf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

np.random.seed(42); tf.random.set_seed(42)
os.makedirs("outputs", exist_ok=True)
SCALE = 200.0

# Additional examples of the same pattern: k = 1, 1.25, 1.5, ..., 30
ks = np.arange(1, 30.25, 0.25)
X = np.array([[k, 2 * k, 3 * k, 4 * k] for k in ks], dtype=np.float32)
y = np.array([5 * k for k in ks], dtype=np.float32)

# Held-out set: 20% of the sequences, never seen in training
perm = np.random.permutation(len(X)); n_test = int(0.2 * len(X))
X_test, y_test = X[perm[:n_test]], y[perm[:n_test]]
X_train, y_train = X[perm[n_test:]], y[perm[n_test:]]
print("Train sequences:", len(X_train), " Held-out:", len(X_test))

# LSTM input format: (samples, time steps, features)
X_train_r = (X_train / SCALE).reshape(-1, 4, 1)
X_test_r = (X_test / SCALE).reshape(-1, 4, 1)
print("LSTM input shape:", X_train_r.shape)

model = tf.keras.Sequential([
    tf.keras.Input(shape=(4, 1)),
    tf.keras.layers.LSTM(32),
    tf.keras.layers.Dense(1),
])
model.compile(optimizer=tf.keras.optimizers.Adam(0.005), loss="mse", metrics=["mae"])
model.summary()
history = model.fit(X_train_r, y_train / SCALE, epochs=500, batch_size=16,
                    validation_split=0.1, verbose=0)

pred_test = model.predict(X_test_r, verbose=0).ravel() * SCALE
mae = np.mean(np.abs(pred_test - y_test)); rmse = np.sqrt(np.mean((pred_test - y_test) ** 2))
print(f"Held-out MAE = {mae:.3f}, RMSE = {rmse:.3f}")
for xs, t, p in zip(X_test[:5], y_test[:5], pred_test[:5]):
    print(f"  {xs.tolist()} -> predicted {p:.2f} (true {t:g})")

examples = np.array([[10, 20, 30, 40], [15, 30, 45, 60], [5, 10, 15, 20]], dtype=np.float32)
pred = model.predict((examples / SCALE).reshape(-1, 4, 1), verbose=0).ravel() * SCALE
print("\nGiven examples:")
for xs, p in zip(examples, pred):
    print(f"  {xs.astype(int).tolist()} -> {p:.2f}  (rounded {round(p)})")

fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].plot(history.history["loss"], label="train"); ax[0].plot(history.history["val_loss"], label="val")
ax[0].set_yscale("log"); ax[0].set_title("MSE loss"); ax[0].legend()
ax[1].scatter(y_test, pred_test); ax[1].plot([0, 150], [0, 150], "r--")
ax[1].set_xlabel("True next number"); ax[1].set_ylabel("Predicted"); ax[1].set_title("Held-out sequences")
plt.tight_layout(); plt.savefig("outputs/p15_results.png", dpi=110)
