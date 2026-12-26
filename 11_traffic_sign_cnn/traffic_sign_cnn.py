# Traffic sign classification (GTSRB, 43 classes) with a CNN
# Data: German Traffic Sign Recognition Benchmark, official archives from
#   https://sid.erda.dk/public/archives/daaeac0d7ce1152aea9b61d9f1e19370/
#   (GTSRB_Final_Training_Images.zip, GTSRB_Final_Test_Images.zip, GTSRB_Final_Test_GT.zip) in data/.
# Train/validation come from the official training set, split by physical "track" (each track is
# 30 near-identical frames of one sign) so validation images are really unseen.
# Test = official GTSRB test set (12,630 images).
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np
import pandas as pd
import tensorflow as tf
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEED = 42
np.random.seed(SEED); tf.random.set_seed(SEED)
os.makedirs("outputs", exist_ok=True)
IMG = 32
TRAIN_DIR = "data/GTSRB/Final_Training/Images"
TEST_DIR = "data/GTSRB/Final_Test/Images"
SIGN_NAMES = ["Speed limit 20", "Speed limit 30", "Speed limit 50", "Speed limit 60", "Speed limit 70",
    "Speed limit 80", "End speed limit 80", "Speed limit 100", "Speed limit 120", "No passing",
    "No passing >3.5t", "Right-of-way at intersection", "Priority road", "Yield", "Stop", "No vehicles",
    "Vehicles >3.5t prohibited", "No entry", "General caution", "Dangerous curve left",
    "Dangerous curve right", "Double curve", "Bumpy road", "Slippery road", "Road narrows on right",
    "Road work", "Traffic signals", "Pedestrians", "Children crossing", "Bicycles crossing",
    "Beware of ice/snow", "Wild animals crossing", "End of all limits", "Turn right ahead",
    "Turn left ahead", "Ahead only", "Go straight or right", "Go straight or left", "Keep right",
    "Keep left", "Roundabout mandatory", "End of no passing", "End no passing >3.5t"]

def load_img(path):
    return np.asarray(Image.open(path).convert("RGB").resize((IMG, IMG)), dtype=np.uint8)

# ---- load training images (folder per class) ----
X, y, track = [], [], []
for c in range(43):
    folder = os.path.join(TRAIN_DIR, f"{c:05d}")
    for f in sorted(os.listdir(folder)):
        if f.endswith(".ppm"):
            X.append(load_img(os.path.join(folder, f))); y.append(c)
            track.append(f"{c}_{f.split('_')[0]}")        # class + track id
X, y, track = np.array(X), np.array(y), np.array(track)

# ---- split by track: ~15% of tracks of every class go to validation ----
val_mask = np.zeros(len(X), bool)
for c in range(43):
    tr = np.unique(track[y == c]); np.random.shuffle(tr)
    n_val = max(1, int(round(0.15 * len(tr))))
    val_mask |= np.isin(track, tr[:n_val])
X_tr, y_tr, X_va, y_va = X[~val_mask], y[~val_mask], X[val_mask], y[val_mask]

# ---- official test set ----
gt = pd.read_csv("data/GT-final_test.csv", sep=";")
X_te = np.array([load_img(os.path.join(TEST_DIR, f)) for f in gt["Filename"]])
y_te = gt["ClassId"].values
print(f"Train: {X_tr.shape}  Val: {X_va.shape}  Test: {X_te.shape}  Classes: 43")

# normalize to [0, 1]
X_tr, X_va, X_te = X_tr / 255.0, X_va / 255.0, X_te / 255.0

model = tf.keras.Sequential([
    tf.keras.Input(shape=(IMG, IMG, 3)),
    tf.keras.layers.Conv2D(32, 3, activation="relu", padding="same"),
    tf.keras.layers.MaxPooling2D(),
    tf.keras.layers.Conv2D(64, 3, activation="relu", padding="same"),
    tf.keras.layers.MaxPooling2D(),
    tf.keras.layers.Conv2D(128, 3, activation="relu", padding="same"),
    tf.keras.layers.MaxPooling2D(),
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(128, activation="relu"),
    tf.keras.layers.Dropout(0.4),
    tf.keras.layers.Dense(43, activation="softmax"),
])
model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
model.summary()
history = model.fit(X_tr, y_tr, validation_data=(X_va, y_va), epochs=8, batch_size=128,
                    shuffle=True, verbose=2)

_, train_acc = model.evaluate(X_tr, y_tr, verbose=0)
_, test_acc = model.evaluate(X_te, y_te, verbose=0)
print(f"\nTraining accuracy: {train_acc:.4f}")
print(f"Test accuracy (official GTSRB test set): {test_acc:.4f}")

# Predict selected unseen test images
idx = np.random.choice(len(X_te), 8, replace=False)
pred = np.argmax(model.predict(X_te[idx], verbose=0), axis=1)
plt.figure(figsize=(13, 2.8))
for k, i in enumerate(idx):
    print(f"Test image {i}: predicted = {SIGN_NAMES[pred[k]]}, actual = {SIGN_NAMES[y_te[i]]}")
    plt.subplot(1, 8, k + 1); plt.imshow(X_te[i]); plt.axis("off")
    plt.title(f"P: {SIGN_NAMES[pred[k]]}\nA: {SIGN_NAMES[y_te[i]]}", fontsize=6)
plt.tight_layout(); plt.savefig("outputs/p11_predictions.png", dpi=120)

fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].plot(history.history["loss"], label="train"); ax[0].plot(history.history["val_loss"], label="val")
ax[0].set_title("Loss"); ax[0].legend()
ax[1].plot(history.history["accuracy"], label="train"); ax[1].plot(history.history["val_accuracy"], label="val")
ax[1].set_title("Accuracy"); ax[1].legend()
plt.tight_layout(); plt.savefig("outputs/p11_curves.png", dpi=110)
