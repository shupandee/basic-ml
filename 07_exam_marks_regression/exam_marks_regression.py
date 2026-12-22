# Student exam-marks prediction (regression ANN) on a generated dataset
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

np.random.seed(42); tf.random.set_seed(42)
os.makedirs("outputs", exist_ok=True)

# Generate 200 student records
n = 200
hours = np.random.uniform(0, 10, n)            # study hours per day
attendance = np.random.uniform(50, 100, n)     # %
assignment = np.random.uniform(0, 10, n)       # assignment score out of 10
marks = 4 * hours + 0.3 * attendance + 2 * assignment + np.random.normal(0, 3, n)
marks = np.clip(marks, 0, 100)
df = pd.DataFrame({"Hours": hours, "Attendance": attendance, "Assignment": assignment, "Marks": marks})
print(df.head().round(2)); print("Records:", len(df))

X = df[["Hours", "Attendance", "Assignment"]].values
y = df["Marks"].values
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train); X_test = scaler.transform(X_test)

model = tf.keras.Sequential([
    tf.keras.Input(shape=(3,)),
    tf.keras.layers.Dense(32, activation="relu"),
    tf.keras.layers.Dense(16, activation="relu"),
    tf.keras.layers.Dense(1),                      # linear output for regression
])
model.compile(optimizer=tf.keras.optimizers.Adam(0.01), loss="mse", metrics=["mae"])
model.summary()
history = model.fit(X_train, y_train, epochs=200, batch_size=16, validation_split=0.2, verbose=0)

y_pred = model.predict(X_test, verbose=0).ravel()
mae = mean_absolute_error(y_test, y_pred); mse = mean_squared_error(y_test, y_pred)
print(f"Test MAE = {mae:.3f}, MSE = {mse:.3f}, RMSE = {np.sqrt(mse):.3f}")

print("\nActual vs Predicted (first 8 test students):")
for a, p in zip(y_test[:8], y_pred[:8]):
    print(f"  actual = {a:6.2f}   predicted = {p:6.2f}")

new = np.array([[8, 90, 9], [3, 60, 4], [5, 75, 7]])
new_pred = model.predict(scaler.transform(new), verbose=0).ravel()
print("\nNew students [hours, attendance, assignment] -> predicted marks")
for s, p in zip(new, new_pred):
    print(f"  {s.tolist()} -> {p:.2f}")

fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].plot(history.history["loss"], label="train"); ax[0].plot(history.history["val_loss"], label="val")
ax[0].set_title("MSE loss"); ax[0].set_yscale("log"); ax[0].legend()
ax[1].scatter(y_test, y_pred); ax[1].plot([20, 90], [20, 90], "r--")
ax[1].set_xlabel("Actual marks"); ax[1].set_ylabel("Predicted marks"); ax[1].set_title("Actual vs Predicted")
plt.tight_layout(); plt.savefig("outputs/p07_results.png", dpi=110)
