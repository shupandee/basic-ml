# 17: Weather forecasting with LSTM

**Aim:** Predict tomorrow's minimum temperature.

**Approach:** Sliding windows over daily temperatures, LSTM(32) -> Dense(1), compared with a naive yesterday's-temperature baseline.

**Data:** Melbourne daily minimum temperatures 1981-1990, loaded from a public URL (or data/daily-min-temperatures.csv if present).

## How to run

```bash
cd 17_weather_forecast_lstm
python weather_forecast_lstm.py
```

Plots and other files are written to `outputs/`. A sample run's console output is in [`results/output.txt`](results/output.txt).

![weather](results/weather.png)
