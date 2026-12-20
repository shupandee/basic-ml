# 05: Diabetes prediction (Pima Indians)

**Aim:** Binary classification of diabetic vs. non-diabetic patients.

**Approach:** Standardizes the 8 clinical features, trains Dense(16) -> Dense(8) -> Dense(1, sigmoid), and reports accuracy, precision, recall and the confusion matrix.

**Data:** Pima Indians Diabetes CSV, loaded from a public URL (or data/pima.csv if present).

## How to run

```bash
cd 05_diabetes_classification
python diabetes_classification.py
```

Plots and other files are written to `outputs/`. A sample run's console output is in [`results/output.txt`](results/output.txt).

![curves](results/curves.png)
