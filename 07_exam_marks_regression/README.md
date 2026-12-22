# 07: Exam marks regression

**Aim:** Predict exam marks from study hours, attendance and assignment score.

**Approach:** Generates a synthetic student dataset, then trains a regression ANN (Dense(32) -> Dense(16) -> Dense(1)) on MSE and reports MAE/RMSE.

**Data:** Synthetic data generated in the script.

## How to run

```bash
cd 07_exam_marks_regression
python exam_marks_regression.py
```

Plots and other files are written to `outputs/`. A sample run's console output is in [`results/output.txt`](results/output.txt).

![results](results/results.png)
