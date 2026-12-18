# Handwritten digit classification (MNIST) with a simple neural network
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np
import tensorflow as tf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

np.random.seed(42); tf.random.set_seed(42)
os.makedirs("outputs", exist_ok=True)

# Load MNIST
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
print("Train:", x_train.shape, " Test:", x_test.shape)

# Show five sample images with labels
plt.figure(figsize=(8, 2))
for i in range(5):
    plt.subplot(1, 5, i + 1); plt.imshow(x_train[i], cmap="gray")
    plt.title(f"Label: {y_train[i]}"); plt.axis("off")
plt.tight_layout(); plt.savefig("outputs/p03_samples.png", dpi=110)

# Normalize to [0, 1]
x_train, x_test = x_train / 255.0, x_test / 255.0

# Simple network: input -> hidden(128, ReLU) -> output(10, softmax)
model = tf.keras.Sequential([
    tf.keras.Input(shape=(28, 28)),
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(128, activation="relu"),
    tf.keras.layers.Dense(10, activation="softmax"),
])
model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
model.summary()

history = model.fit(x_train, y_train, epochs=5, batch_size=128, validation_split=0.1, verbose=2)

train_loss, train_acc = model.evaluate(x_train, y_train, verbose=0)
test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
print(f"\nTraining accuracy: {train_acc:.4f}")
print(f"Test accuracy:     {test_acc:.4f}")

# Predict selected test images
idx = [0, 1, 2, 3, 4, 5]
pred = np.argmax(model.predict(x_test[idx], verbose=0), axis=1)
for i, p in zip(idx, pred):
    print(f"Test image {i}: predicted = {p}, actual = {y_test[i]}")

# Training curves
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].plot(history.history["loss"], label="train"); ax[0].plot(history.history["val_loss"], label="val")
ax[0].set_title("Loss"); ax[0].legend()
ax[1].plot(history.history["accuracy"], label="train"); ax[1].plot(history.history["val_accuracy"], label="val")
ax[1].set_title("Accuracy"); ax[1].legend()
plt.tight_layout(); plt.savefig("outputs/p03_curves.png", dpi=110)
