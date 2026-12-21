# Multi-class classification of Iris flowers with an ANN
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np
import tensorflow as tf
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

np.random.seed(42); tf.random.set_seed(42)
os.makedirs("outputs", exist_ok=True)

iris = load_iris()
X, y = iris.data, iris.target
names = ["Iris Setosa", "Iris Versicolor", "Iris Virginica"]
print("Features:", iris.feature_names)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train); X_test = scaler.transform(X_test)

# One-hot encode the three classes
y_train_oh = tf.keras.utils.to_categorical(y_train, 3)
y_test_oh = tf.keras.utils.to_categorical(y_test, 3)

model = tf.keras.Sequential([
    tf.keras.Input(shape=(4,)),
    tf.keras.layers.Dense(16, activation="relu"),
    tf.keras.layers.Dense(8, activation="relu"),
    tf.keras.layers.Dense(3, activation="softmax"),
])
model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
model.summary()

history = model.fit(X_train, y_train_oh, epochs=100, batch_size=8, validation_split=0.2, verbose=0)
_, train_acc = model.evaluate(X_train, y_train_oh, verbose=0)
_, test_acc = model.evaluate(X_test, y_test_oh, verbose=0)
print(f"Training accuracy: {train_acc:.4f}")
print(f"Test accuracy:     {test_acc:.4f}")

# Predictions for selected records (raw cm values)
samples = np.array([[5.1, 3.5, 1.4, 0.2], [6.0, 2.9, 4.5, 1.5], [6.9, 3.1, 5.4, 2.1]])
probs = model.predict(scaler.transform(samples), verbose=0)
for s, p in zip(samples, probs):
    print(f"{s} -> {names[np.argmax(p)]} (prob {p.max():.3f})")

fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].plot(history.history["loss"], label="train"); ax[0].plot(history.history["val_loss"], label="val")
ax[0].set_title("Loss"); ax[0].legend()
ax[1].plot(history.history["accuracy"], label="train"); ax[1].plot(history.history["val_accuracy"], label="val")
ax[1].set_title("Accuracy"); ax[1].legend()
plt.tight_layout(); plt.savefig("outputs/p06_curves.png", dpi=110)
