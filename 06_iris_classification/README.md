# 06: Iris flower classification

**Aim:** Multi-class classification of the three Iris species.

**Approach:** One-hot labels, standardized features, Dense(16) -> Dense(8) -> Dense(3, softmax) with categorical cross-entropy.

**Data:** Iris dataset from scikit-learn.

## How to run

```bash
cd 06_iris_classification
python iris_classification.py
```

Plots and other files are written to `outputs/`. A sample run's console output is in [`results/output.txt`](results/output.txt).

![curves](results/curves.png)
