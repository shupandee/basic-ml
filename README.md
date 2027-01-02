# basic-ml

Basic machine learning and deep learning exercises in TensorFlow and Keras, from tensor operations and linear regression up to CNNs, RNNs and LSTMs. Each folder is a small, self-contained script with its own README and a sample run's output.

## Setup

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

Then `cd` into a folder and run its script. Most exercises download their data automatically through Keras or a public URL; the few that need a manual download say so in their README. Everything trains on a CPU in a few minutes.

## Exercises

<!-- INDEX:START -->
| # | Topic | Folder |
|---|---|---|
| 01 | Tensor basics | [01_tensor_basics](./01_tensor_basics) |
| 02 | Linear regression with gradient descent | [02_linear_regression_gd](./02_linear_regression_gd) |
| 03 | MNIST digits with a dense network | [03_mnist_dense](./03_mnist_dense) |
| 04 | Pass/fail prediction from study hours | [04_pass_fail_ann](./04_pass_fail_ann) |
| 05 | Diabetes prediction (Pima Indians) | [05_diabetes_classification](./05_diabetes_classification) |
| 06 | Iris flower classification | [06_iris_classification](./06_iris_classification) |
| 07 | Exam marks regression | [07_exam_marks_regression](./07_exam_marks_regression) |
| 08 | CNN on MNIST | [08_mnist_cnn](./08_mnist_cnn) |
| 09 | CNN on Fashion-MNIST | [09_fashion_mnist_cnn](./09_fashion_mnist_cnn) |
| 10 | Cats vs. dogs CNN | [10_cats_vs_dogs_cnn](./10_cats_vs_dogs_cnn) |
| 11 | Traffic sign recognition (GTSRB) | [11_traffic_sign_cnn](./11_traffic_sign_cnn) |
| 12 | SimpleRNN: next number in a sequence | [12_simple_rnn_sequence](./12_simple_rnn_sequence) |
| 13 | Stock price prediction with SimpleRNN | [13_stock_price_rnn](./13_stock_price_rnn) |
| 14 | IMDB sentiment with SimpleRNN | [14_imdb_sentiment_rnn](./14_imdb_sentiment_rnn) |
| 15 | LSTM: next number in a sequence | [15_lstm_sequence](./15_lstm_sequence) |
| 16 | IMDB sentiment with LSTM | [16_imdb_sentiment_lstm](./16_imdb_sentiment_lstm) |
| 17 | Weather forecasting with LSTM | [17_weather_forecast_lstm](./17_weather_forecast_lstm) |
| 18 | SimpleRNN vs. LSTM on a time series | [18_rnn_vs_lstm](./18_rnn_vs_lstm) |
<!-- INDEX:END -->

## Coming up

<!-- UPCOMING:START -->
All exercises are up.
<!-- UPCOMING:END -->
