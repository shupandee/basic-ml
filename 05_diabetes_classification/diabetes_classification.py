# Binary classification (diabetic / non-diabetic) on Pima Indians Diabetes dataset
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

np.random.seed(42); tf.random.set_seed(42)
os.makedirs("outputs", exist_ok=True)

# Load dataset (UCI Pima Indians Diabetes, copy from github.com/jbrownlee/Datasets)
URL = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"
cols = ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness", "Insulin",
        "BMI", "DiabetesPedigree", "Age", "Outcome"]
path = "data/pima.csv" if os.path.exists("data/pima.csv") else URL
df = pd.read_csv(path, header=None, names=cols)
pd.set_option("display.width", 110); pd.set_option("display.max_columns", 20)
print("Shape:", df.shape)
print(df.head())
print("\nTarget counts:\n", df["Outcome"].value_counts())

# Zeros in these columns are physically impossible -> treat as missing, fill with median
invalid_cols = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
print("\nZero (invalid) counts:\n", (df[invalid_cols] == 0).sum())
df[invalid_cols] = df[invalid_cols].replace(0, np.nan)
df[invalid_cols] = df[invalid_cols].fillna(df[invalid_cols].median())

X = df.drop("Outcome", axis=1).values
y = df["Outcome"].values

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# ANN with two hidden layers
model = tf.keras.Sequential([
    tf.keras.Input(shape=(8,)),
    tf.keras.layers.Dense(16, activation="relu"),
    tf.keras.layers.Dense(8, activation="relu"),
    tf.keras.layers.Dense(1, activation="sigmoid"),
])
model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
model.summary()

history = model.fit(X_train, y_train, epochs=100, batch_size=32, validation_split=0.2, verbose=0)
print(f"Final epoch: train acc = {history.history['accuracy'][-1]:.4f}, val acc = {history.history['val_accuracy'][-1]:.4f}")

_, train_acc = model.evaluate(X_train, y_train, verbose=0)
y_pred = (model.predict(X_test, verbose=0).ravel() >= 0.5).astype(int)
print(f"\nTraining accuracy: {train_acc:.4f}")
print(f"Test accuracy:     {accuracy_score(y_test, y_pred):.4f}")
print(f"Test precision:    {precision_score(y_test, y_pred):.4f}")
print(f"Test recall:       {recall_score(y_test, y_pred):.4f}")
print("Confusion matrix [[TN FP] [FN TP]]:\n", confusion_matrix(y_test, y_pred))

# Predict a new patient record
new_patient = np.array([[2, 150, 80, 30, 120, 33.5, 0.6, 45]])
p = model.predict(scaler.transform(new_patient), verbose=0)[0, 0]
print(f"\nNew patient {new_patient.tolist()[0]}")
print(f"P(diabetic) = {p:.4f} -> {'Diabetic' if p >= 0.5 else 'Non-diabetic'}")

fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].plot(history.history["loss"], label="train"); ax[0].plot(history.history["val_loss"], label="val")
ax[0].set_title("Loss"); ax[0].legend()
ax[1].plot(history.history["accuracy"], label="train"); ax[1].plot(history.history["val_accuracy"], label="val")
ax[1].set_title("Accuracy"); ax[1].legend()
plt.tight_layout(); plt.savefig("outputs/p05_curves.png", dpi=110)
