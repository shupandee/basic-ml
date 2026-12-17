# 02: Linear regression with gradient descent

**Aim:** Fit a straight line (house price vs. area) from scratch.

**Approach:** Defines trainable weight and bias variables, uses tf.GradientTape with an SGD optimizer on MSE loss, then predicts the price for a new area and plots the fit.

**Data:** Tiny hand-made dataset defined in the script.

## How to run

```bash
cd 02_linear_regression_gd
python linear_regression_gd.py
```

Plots and other files are written to `outputs/`. A sample run's console output is in [`results/output.txt`](results/output.txt).

![regression](results/regression.png)
