# 04: Pass/fail prediction from study hours

**Aim:** Predict whether a student passes from hours studied.

**Approach:** A tiny ANN, Dense(8, ReLU) -> Dense(1, sigmoid), trained with binary cross-entropy, then queried on unseen hour values.

**Data:** Small dataset defined in the script.

## How to run

```bash
cd 04_pass_fail_ann
python pass_fail_ann.py
```

Plots and other files are written to `outputs/`. A sample run's console output is in [`results/output.txt`](results/output.txt).

![curves](results/curves.png)
