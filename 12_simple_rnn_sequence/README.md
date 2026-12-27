# 12: SimpleRNN: next number in a sequence

**Aim:** Predict the next term of an arithmetic sequence.

**Approach:** Builds many 4-step arithmetic sequences, scales them, and trains SimpleRNN(32) -> Dense(1) to predict the 5th term.

**Data:** Generated in the script.

## How to run

```bash
cd 12_simple_rnn_sequence
python simple_rnn_sequence.py
```

Plots and other files are written to `outputs/`. A sample run's console output is in [`results/output.txt`](results/output.txt).

![results](results/results.png)
