# 16: IMDB sentiment with LSTM

**Aim:** Classify movie reviews using an LSTM.

**Approach:** Same preprocessing as the SimpleRNN version, with an LSTM(32) layer instead, so the two can be compared.

**Data:** IMDB reviews, downloaded automatically by Keras.

## How to run

```bash
cd 16_imdb_sentiment_lstm
python imdb_sentiment_lstm.py
```

Plots and other files are written to `outputs/`. A sample run's console output is in [`results/output.txt`](results/output.txt).

![curves](results/curves.png)
