# Basic TensorFlow Operations
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"   # hide TF info logs
import tensorflow as tf

# Create the two tensors
A = tf.constant([[2, 4], [6, 8]], dtype=tf.float32)
B = tf.constant([[1, 3], [5, 7]], dtype=tf.float32)
print("A =\n", A.numpy())
print("B =\n", B.numpy())

print("\nA + B =\n", tf.add(A, B).numpy())            # addition
print("\nA - B =\n", tf.subtract(A, B).numpy())       # subtraction
print("\nA * B (element-wise) =\n", tf.multiply(A, B).numpy())
print("\nA @ B (matrix mult) =\n", tf.matmul(A, B).numpy())
print("\nTranspose of A =\n", tf.transpose(A).numpy())
print("\nMean of A =", tf.reduce_mean(A).numpy())
print("Sum of A  =", tf.reduce_sum(A).numpy())
