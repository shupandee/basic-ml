# Fashion-MNIST clothing classification with a CNN
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

np.random.seed(42); tf.random.set_seed(42)
os.makedirs("outputs", exist_ok=True)
class_names = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
               "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]

(x_train, y_train), (x_test, y_test) = tf.keras.datasets.fashion_mnist.load_data()
x_train = x_train.reshape(-1, 28, 28, 1).astype("float32") / 255.0
x_test = x_test.reshape(-1, 28, 28, 1).astype("float32") / 255.0

model = tf.keras.Sequential([
    tf.keras.Input(shape=(28, 28, 1)),
    tf.keras.layers.Conv2D(32, (3, 3), activation="relu"),
    tf.keras.layers.MaxPooling2D((2, 2)),
    tf.keras.layers.Conv2D(64, (3, 3), activation="relu"),
    tf.keras.layers.MaxPooling2D((2, 2)),
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(128, activation="relu"),
    tf.keras.layers.Dropout(0.3),
    tf.keras.layers.Dense(10, activation="softmax"),
])
model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
model.summary()
history = model.fit(x_train, y_train, epochs=5, batch_size=128, validation_split=0.1, verbose=2)

_, train_acc = model.evaluate(x_train, y_train, verbose=0)
_, test_acc = model.evaluate(x_test, y_test, verbose=0)
print(f"\nTraining accuracy: {train_acc:.4f}")
print(f"Test accuracy:     {test_acc:.4f}")

y_pred = np.argmax(model.predict(x_test, verbose=0), axis=1)
print("\nClassification report (test set):")
print(classification_report(y_test, y_pred, target_names=class_names, digits=3))

idx = np.arange(8)
plt.figure(figsize=(12, 2.4))
for k, i in enumerate(idx):
    print(f"Test image {i}: predicted = {class_names[y_pred[i]]}, actual = {class_names[y_test[i]]}")
    plt.subplot(1, 8, k + 1); plt.imshow(x_test[i].squeeze(), cmap="gray"); plt.axis("off")
    plt.title(f"P: {class_names[y_pred[i]]}\nA: {class_names[y_test[i]]}", fontsize=7)
plt.tight_layout(); plt.savefig("outputs/p09_predictions.png", dpi=110)

fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].plot(history.history["loss"], label="train"); ax[0].plot(history.history["val_loss"], label="val")
ax[0].set_title("Loss"); ax[0].legend()
ax[1].plot(history.history["accuracy"], label="train"); ax[1].plot(history.history["val_accuracy"], label="val")
ax[1].set_title("Accuracy"); ax[1].legend()
plt.tight_layout(); plt.savefig("outputs/p09_curves.png", dpi=110)
