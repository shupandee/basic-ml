# 13: Stock price prediction with SimpleRNN

**Aim:** Predict the next-day closing price of AAPL.

**Approach:** Min-max scales daily closes, builds sliding windows, trains SimpleRNN(50) -> Dense(1), and compares against a naive yesterday's-close baseline.

**Data:** AAPL daily closes 2015-2024, downloaded with yfinance on first run and cached to data/AAPL.csv.

## How to run

```bash
cd 13_stock_price_rnn
python stock_price_rnn.py
```

Plots and other files are written to `outputs/`. A sample run's console output is in [`results/output.txt`](results/output.txt).

![stock](results/stock.png)
