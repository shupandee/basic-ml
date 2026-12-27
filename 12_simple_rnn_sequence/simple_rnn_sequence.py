# SimpleRNN - predict the next number of a sequence
# Pattern: arithmetic sequences of 4 numbers, e.g. 1,2,3,4 -> 5 ; 2,4,6,8 -> 10 ; 3,6,9,12 -> 15 ; 5,10,15,20 -> 25
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np
import tensorflow as tf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

np.random.seed(42); tf.random.set_seed(42)
os.makedirs("outputs", exist_ok=True)
SCALE = 100.0        # divide all values by 100 so the network sees small numbers

# Create dataset: start s = 1..20, step d = 1..10  ->  [s, s+d, s+2d, s+3d] -> s+4d
X, y = [], []
for s in range(1, 21):
    for d in range(1, 11):
        X.append([s + k * d for k in range(4)]); y.append(s + 4 * d)
X, y = np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)

# Hold out 20% of sequences for testing
perm = np.random.permutation(len(X)); n_test = int(0.2 * len(X))
X_test, y_test = X[perm[:n_test]], y[perm[:n_test]]
X_train, y_train = X[perm[n_test:]], y[perm[n_test:]]
print("Train sequences:", len(X_train), " Held-out sequences:", len(X_test))

# Reshape to (samples, time steps, features) = (N, 4, 1)
X_train_r = (X_train / SCALE).reshape(-1, 4, 1)
X_test_r = (X_test / SCALE).reshape(-1, 4, 1)
print("Input shape for RNN:", X_train_r.shape)

model = tf.keras.Sequential([
    tf.keras.Input(shape=(4, 1)),
    tf.keras.layers.SimpleRNN(32, activation="tanh"),
    tf.keras.layers.Dense(1),
])
model.compile(optimizer=tf.keras.optimizers.Adam(0.005), loss="mse", metrics=["mae"])
model.summary()
history = model.fit(X_train_r, y_train / SCALE, epochs=300, batch_size=16,
                    validation_split=0.1, verbose=0)

# Error on held-out sequences (in original units)
pred_test = model.predict(X_test_r, verbose=0).ravel() * SCALE
mae = np.mean(np.abs(pred_test - y_test)); rmse = np.sqrt(np.mean((pred_test - y_test) ** 2))
print(f"Held-out MAE = {mae:.3f}, RMSE = {rmse:.3f}")
print("Some held-out predictions:")
for xs, t, p in zip(X_test[:5], y_test[:5], pred_test[:5]):
    print(f"  {xs.astype(int).tolist()} -> predicted {p:.2f} (true {int(t)})")

# The example sequences from the problem statement
examples = np.array([[1, 2, 3, 4], [2, 4, 6, 8], [3, 6, 9, 12], [5, 10, 15, 20]], dtype=np.float32)
pred = model.predict((examples / SCALE).reshape(-1, 4, 1), verbose=0).ravel() * SCALE
print("\nGiven examples:")
for xs, p in zip(examples, pred):
    print(f"  {xs.astype(int).tolist()} -> {p:.2f}  (rounded {round(p)})")

fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].plot(history.history["loss"], label="train"); ax[0].plot(history.history["val_loss"], label="val")
ax[0].set_yscale("log"); ax[0].set_title("MSE loss"); ax[0].legend()
ax[1].scatter(y_test, pred_test); ax[1].plot([0, 60], [0, 60], "r--")
ax[1].set_xlabel("True next number"); ax[1].set_ylabel("Predicted"); ax[1].set_title("Held-out sequences")
plt.tight_layout(); plt.savefig("outputs/p12_results.png", dpi=110)
