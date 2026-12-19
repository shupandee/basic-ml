# Simple ANN - Pass/Fail from study hours
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np
import tensorflow as tf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

np.random.seed(42); tf.random.set_seed(42)
os.makedirs("outputs", exist_ok=True)

# Dataset: 1-3 hours -> Fail (0), 4-8 hours -> Pass (1)
X = np.array([1, 2, 3, 4, 5, 6, 7, 8], dtype=np.float32).reshape(-1, 1)
y = np.array([0, 0, 0, 1, 1, 1, 1, 1], dtype=np.float32)
X_s = X / 10.0   # simple scaling

# 1 input -> hidden (8, ReLU) -> output (1, Sigmoid)
model = tf.keras.Sequential([
    tf.keras.Input(shape=(1,)),
    tf.keras.layers.Dense(8, activation="relu"),
    tf.keras.layers.Dense(1, activation="sigmoid"),
])
model.compile(optimizer=tf.keras.optimizers.Adam(0.05), loss="binary_crossentropy", metrics=["accuracy"])
model.summary()

history = model.fit(X_s, y, epochs=300, verbose=0)
loss, acc = model.evaluate(X_s, y, verbose=0)
print(f"Training loss = {loss:.4f}, Training accuracy = {acc:.4f}")

# Predict new study-hour values
new_hours = np.array([0.5, 2.5, 3.5, 4.5, 6, 9], dtype=np.float32).reshape(-1, 1)
probs = model.predict(new_hours / 10.0, verbose=0).ravel()
print("\nHours | P(Pass) | Class")
for h, p in zip(new_hours.ravel(), probs):
    print(f"{h:5.1f} | {p:.4f}  | {'Pass' if p >= 0.5 else 'Fail'}")

fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].plot(history.history["loss"]); ax[0].set_title("Training loss")
ax[1].plot(history.history["accuracy"]); ax[1].set_title("Training accuracy")
plt.tight_layout(); plt.savefig("outputs/p04_curves.png", dpi=110)
