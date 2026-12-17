# Linear Regression using TensorFlow (gradient descent)
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np
import tensorflow as tf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

tf.random.set_seed(42)

# Input (sq. ft.) and output (lakhs) tensors
X = tf.constant([500, 800, 1000, 1200, 1500], dtype=tf.float32)
Y = tf.constant([10, 16, 20, 24, 30], dtype=tf.float32)

# Scale input (divide by 1000) so plain gradient descent converges quickly
X_s = X / 1000.0

# Model parameters: y = w * x_s + b
w = tf.Variable(0.0)
b = tf.Variable(0.0)
lr = 0.1
optimizer = tf.keras.optimizers.SGD(learning_rate=lr)

losses = []
for epoch in range(2000):
    with tf.GradientTape() as tape:
        y_pred = w * X_s + b
        mse = tf.reduce_mean(tf.square(Y - y_pred))      # Mean Squared Error
    grads = tape.gradient(mse, [w, b])
    optimizer.apply_gradients(zip(grads, [w, b]))
    losses.append(mse.numpy())
    if epoch % 400 == 0:
        print(f"Epoch {epoch:4d}  MSE = {mse.numpy():.6f}")

final_mse = tf.reduce_mean(tf.square(Y - (w * X_s + b))).numpy()
slope = w.numpy() / 1000.0          # convert back to lakhs per sq. ft.
print(f"\nLearned slope (lakhs per sq.ft.) = {slope:.6f}")
print(f"Learned intercept (lakhs)        = {b.numpy():.6f}")
print(f"Final MSE                        = {final_mse:.8f}")

pred = w * (1100 / 1000.0) + b
print(f"\nPredicted price for 1100 sq.ft.  = {pred.numpy():.4f} lakhs")

# Plot data and fitted line
os.makedirs("outputs", exist_ok=True)
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].scatter(X, Y, label="data")
xs = np.linspace(400, 1600, 50)
ax[0].plot(xs, slope * xs + b.numpy(), "r", label="fitted line")
ax[0].scatter([1100], [pred.numpy()], c="g", marker="*", s=150, label="1100 sq.ft.")
ax[0].set_xlabel("Area (sq.ft.)"); ax[0].set_ylabel("Price (lakhs)"); ax[0].legend()
ax[1].plot(losses); ax[1].set_yscale("log"); ax[1].set_title("MSE vs epoch"); ax[1].set_xlabel("epoch")
plt.tight_layout(); plt.savefig("outputs/p02_regression.png", dpi=110)
