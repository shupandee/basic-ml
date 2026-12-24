# 09: CNN on Fashion-MNIST

**Aim:** Classify clothing images into 10 categories.

**Approach:** Conv2D/MaxPooling blocks, Dense(128) with Dropout(0.3), softmax output; prints a per-class classification report.

**Data:** Fashion-MNIST, downloaded automatically by Keras.

## How to run

```bash
cd 09_fashion_mnist_cnn
python fashion_mnist_cnn.py
```

Plots and other files are written to `outputs/`. A sample run's console output is in [`results/output.txt`](results/output.txt).

![curves](results/curves.png)
![predictions](results/predictions.png)
