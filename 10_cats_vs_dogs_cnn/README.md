# 10: Cats vs. dogs CNN

**Aim:** Binary image classification of cats and dogs.

**Approach:** Loads a random 4,000-image subset, light augmentation (random flip), three Conv2D blocks with global average pooling, Dense(64) + Dropout, sigmoid output.

**Data:** Microsoft Kaggle Cats and Dogs (PetImages). Download it and extract to data/catsdogs/PetImages/{Cat,Dog} (see the link at the top of the script).

## How to run

```bash
cd 10_cats_vs_dogs_cnn
python cats_vs_dogs_cnn.py
```

Plots and other files are written to `outputs/`. A sample run's console output is in [`results/output.txt`](results/output.txt).

![curves](results/curves.png)
![predictions](results/predictions.png)
