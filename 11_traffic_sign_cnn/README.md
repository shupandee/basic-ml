# 11: Traffic sign recognition (GTSRB)

**Aim:** Classify German traffic signs into 43 classes.

**Approach:** Resizes images, splits train/validation by physical track so validation images are unseen, trains a three-block CNN with Dropout, and evaluates on the official test set.

**Data:** GTSRB training images, test images and test ground truth. Download from the link at the top of the script and extract into data/.

## How to run

```bash
cd 11_traffic_sign_cnn
python traffic_sign_cnn.py
```

Plots and other files are written to `outputs/`. A sample run's console output is in [`results/output.txt`](results/output.txt).

![curves](results/curves.png)
![predictions](results/predictions.png)
