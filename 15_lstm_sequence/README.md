# 15: LSTM: next number in a sequence

**Aim:** Predict the next term of a k, 2k, 3k, 4k sequence.

**Approach:** Generates sequences of the pattern, scales them, and trains LSTM(32) -> Dense(1).

**Data:** Generated in the script.

## How to run

```bash
cd 15_lstm_sequence
python lstm_sequence.py
```

Plots and other files are written to `outputs/`. A sample run's console output is in [`results/output.txt`](results/output.txt).

![results](results/results.png)
