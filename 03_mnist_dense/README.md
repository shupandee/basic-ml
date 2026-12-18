# 03: MNIST digits with a dense network

**Aim:** Classify handwritten digits with a simple fully connected network.

**Approach:** Normalizes MNIST, then Flatten -> Dense(128, ReLU) -> Dense(10, softmax), trained with Adam and sparse categorical cross-entropy for 5 epochs.

**Data:** MNIST, downloaded automatically by Keras.

## How to run

```bash
cd 03_mnist_dense
python mnist_dense.py
```

Plots and other files are written to `outputs/`. A sample run's console output is in [`results/output.txt`](results/output.txt).

![curves](results/curves.png)
![samples](results/samples.png)
