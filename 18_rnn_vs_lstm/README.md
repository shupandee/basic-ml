# 18: SimpleRNN vs. LSTM on a time series

**Aim:** Compare SimpleRNN and LSTM on the same forecasting task.

**Approach:** Generates a noisy two-frequency sine series with a trend, trains both models with identical settings, and compares MAE/RMSE on the same test set.

**Data:** Generated in the script.

## How to run

```bash
cd 18_rnn_vs_lstm
python rnn_vs_lstm.py
```

Plots and other files are written to `outputs/`. A sample run's console output is in [`results/output.txt`](results/output.txt).

![compare](results/compare.png)
