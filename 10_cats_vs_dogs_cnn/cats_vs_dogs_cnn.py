# Binary image classification (Cat vs Dog) with a CNN
# Data: Microsoft "Kaggle Cats and Dogs" (PetImages) dataset,
#   https://download.microsoft.com/download/3/E/1/3E1C3F21-ECDB-4869-8368-6DEBA77B919F/kagglecatsanddogs_5340.zip
#   extracted to data/catsdogs/PetImages/{Cat,Dog}. A random subset of 4000 images is used so that
#   training on a CPU finishes quickly (2800 train / 600 validation / 600 test).
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import random
import numpy as np
import tensorflow as tf
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEED = 42
random.seed(SEED); np.random.seed(SEED); tf.random.set_seed(SEED)
os.makedirs("outputs", exist_ok=True)
ROOT = "data/catsdogs/PetImages"
IMG = 128
PER_CLASS = 2000
CLASSES = ["Cat", "Dog"]          # label 0 = Cat, 1 = Dog

def load_class(name, label, n):
    """Read n valid images of one class, resize to 128x128 RGB."""
    files = sorted(os.listdir(os.path.join(ROOT, name)))
    random.shuffle(files)
    X, y = [], []
    for f in files:
        try:
            img = Image.open(os.path.join(ROOT, name, f)).convert("RGB").resize((IMG, IMG))
        except Exception:
            continue                  # skip corrupt files present in this dataset
        X.append(np.asarray(img, dtype=np.uint8)); y.append(label)
        if len(X) == n:
            break
    return X, y

Xc, yc = load_class("Cat", 0, PER_CLASS)
Xd, yd = load_class("Dog", 1, PER_CLASS)
X = np.array(Xc + Xd); y = np.array(yc + yd, dtype=np.float32)
perm = np.random.permutation(len(X)); X, y = X[perm], y[perm]
print("Loaded images:", X.shape, " cats:", int((y == 0).sum()), " dogs:", int((y == 1).sum()))

# 70 / 15 / 15 split  -> train / validation / test
n_tr, n_va = int(0.7 * len(X)), int(0.15 * len(X))
X_tr, y_tr = X[:n_tr], y[:n_tr]
X_va, y_va = X[n_tr:n_tr + n_va], y[n_tr:n_tr + n_va]
X_te, y_te = X[n_tr + n_va:], y[n_tr + n_va:]
print("Train:", len(X_tr), " Val:", len(X_va), " Test:", len(X_te))

def make_ds(X, y, shuffle=False):
    ds = tf.data.Dataset.from_tensor_slices((X, y))
    if shuffle:
        ds = ds.shuffle(len(X), seed=SEED)
    # normalize pixel values to [0, 1]
    return ds.map(lambda a, b: (tf.cast(a, tf.float32) / 255.0, b)).batch(32).prefetch(2)

train_ds, val_ds, test_ds = make_ds(X_tr, y_tr, True), make_ds(X_va, y_va), make_ds(X_te, y_te)

model = tf.keras.Sequential([
    tf.keras.Input(shape=(IMG, IMG, 3)),
    tf.keras.layers.RandomFlip("horizontal", seed=SEED),     # light augmentation (train only)
    tf.keras.layers.Conv2D(32, 3, activation="relu"), tf.keras.layers.MaxPooling2D(),
    tf.keras.layers.Conv2D(64, 3, activation="relu"), tf.keras.layers.MaxPooling2D(),
    tf.keras.layers.Conv2D(128, 3, activation="relu"), tf.keras.layers.MaxPooling2D(),
    tf.keras.layers.GlobalAveragePooling2D(),
    tf.keras.layers.Dense(64, activation="relu"),
    tf.keras.layers.Dropout(0.3),
    tf.keras.layers.Dense(1, activation="sigmoid"),          # Sigmoid output
])
model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="binary_crossentropy", metrics=["accuracy"])
model.summary()
history = model.fit(train_ds, validation_data=val_ds, epochs=30, verbose=2)

_, train_acc = model.evaluate(make_ds(X_tr, y_tr), verbose=0)
_, test_acc = model.evaluate(test_ds, verbose=0)
print(f"\nTraining accuracy: {train_acc:.4f}")
print(f"Test accuracy (unseen images): {test_acc:.4f}")

# Predict some test images that were never used in training
idx = np.arange(8)
probs = model.predict(X_te[idx].astype("float32") / 255.0, verbose=0).ravel()
plt.figure(figsize=(12, 2.6))
for k, i in enumerate(idx):
    pred = CLASSES[int(probs[k] >= 0.5)]
    print(f"Test image {i}: P(Dog) = {probs[k]:.3f} -> predicted {pred}, actual {CLASSES[int(y_te[i])]}")
    plt.subplot(1, 8, k + 1); plt.imshow(X_te[i]); plt.axis("off")
    plt.title(f"P: {pred}\nA: {CLASSES[int(y_te[i])]}", fontsize=8)
plt.tight_layout(); plt.savefig("outputs/p10_predictions.png", dpi=110)

fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].plot(history.history["loss"], label="train"); ax[0].plot(history.history["val_loss"], label="val")
ax[0].set_title("Loss"); ax[0].legend()
ax[1].plot(history.history["accuracy"], label="train"); ax[1].plot(history.history["val_accuracy"], label="val")
ax[1].set_title("Accuracy"); ax[1].legend()
plt.tight_layout(); plt.savefig("outputs/p10_curves.png", dpi=110)
