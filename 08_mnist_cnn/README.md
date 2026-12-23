# 08: CNN on MNIST

**Aim:** Classify handwritten digits with a convolutional network.

**Approach:** Two Conv2D + MaxPooling blocks, then Dense(64) -> Dense(10, softmax), trained with Adam.

**Data:** MNIST, downloaded automatically by Keras.

## How to run

```bash
cd 08_mnist_cnn
python mnist_cnn.py
```

Plots and other files are written to `outputs/`. A sample run's console output is in [`results/output.txt`](results/output.txt).

![curves](results/curves.png)
![predictions](results/predictions.png)
