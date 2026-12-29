# IMDB sentiment classification with a SimpleRNN
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import re
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

np.random.seed(42); tf.random.set_seed(42)
os.makedirs("outputs", exist_ok=True)
VOCAB, MAXLEN = 10000, 200

# IMDB reviews come already tokenized as integer word indices (top 10,000 words)
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.imdb.load_data(num_words=VOCAB)
print("Train reviews:", len(x_train), " Test reviews:", len(x_test))
# Pad / truncate every review to 200 tokens
x_train = pad_sequences(x_train, maxlen=MAXLEN)
x_test = pad_sequences(x_test, maxlen=MAXLEN)
print("Padded shape:", x_train.shape)

model = tf.keras.Sequential([
    tf.keras.Input(shape=(MAXLEN,)),
    tf.keras.layers.Embedding(VOCAB, 32),
    tf.keras.layers.SimpleRNN(32),
    tf.keras.layers.Dense(1, activation="sigmoid"),
])
model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
model.summary()
history = model.fit(x_train, y_train, epochs=4, batch_size=64, validation_split=0.2, verbose=2)

_, train_acc = model.evaluate(x_train, y_train, verbose=0)
_, test_acc = model.evaluate(x_test, y_test, verbose=0)
print(f"\nTraining accuracy: {train_acc:.4f}")
print(f"Test accuracy:     {test_acc:.4f}")

# Tokenize new reviews with the same IMDB word index (index offset 3, 1 = start, 2 = unknown)
word_index = tf.keras.datasets.imdb.get_word_index()
def encode(text):
    ids = [1]
    for w in re.findall(r"[a-z']+", text.lower()):
        i = word_index.get(w, -1) + 3
        ids.append(i if 3 <= i < VOCAB else 2)
    return pad_sequences([ids], maxlen=MAXLEN)

reviews = ["This movie was fantastic, the acting was brilliant and I loved the story.",
           "Absolutely terrible film. Boring plot, awful acting, a complete waste of time.",
           "One of the best films I have seen this year, highly recommended.",
           "I hated it, the worst movie ever made."]
for r in reviews:
    p = model.predict(encode(r), verbose=0)[0, 0]
    print(f"{'Positive' if p >= 0.5 else 'Negative'} ({p:.3f}) : {r}")

fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].plot(history.history["loss"], label="train"); ax[0].plot(history.history["val_loss"], label="val")
ax[0].set_title("Loss"); ax[0].legend()
ax[1].plot(history.history["accuracy"], label="train"); ax[1].plot(history.history["val_accuracy"], label="val")
ax[1].set_title("Accuracy"); ax[1].legend()
plt.tight_layout(); plt.savefig("outputs/p14_curves.png", dpi=110)
