# 14: IMDB sentiment with SimpleRNN

**Aim:** Classify movie reviews as positive or negative.

**Approach:** Top-10k vocabulary, reviews padded to 200 tokens, Embedding(32) -> SimpleRNN(32) -> sigmoid; also scores a few custom reviews.

**Data:** IMDB reviews, downloaded automatically by Keras.

## How to run

```bash
cd 14_imdb_sentiment_rnn
python imdb_sentiment_rnn.py
```

Plots and other files are written to `outputs/`. A sample run's console output is in [`results/output.txt`](results/output.txt).

![curves](results/curves.png)
