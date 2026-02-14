import tensorflow as tf
import os

# Print TensorFlow version and GPU availability
print("TensorFlow version:", tf.__version__)
print("Is GPU available:", tf.config.list_physical_devices('GPU'))

# Check CUDA environment variables
print("\nCUDA Environment Variables:")
print("CUDA_VISIBLE_DEVICES:", os.environ.get('CUDA_VISIBLE_DEVICES', 'Not set'))

# Try to force TensorFlow to use GPU
os.environ['CUDA_VISIBLE_DEVICES'] = '0'
print("After setting CUDA_VISIBLE_DEVICES to 0:")
print("Is GPU available:", tf.config.list_physical_devices('GPU'))

# Test GPU with a simple operation
try:
    with tf.device('/GPU:0'):
        a = tf.constant([[1.0, 2.0], [3.0, 4.0]])
        b = tf.constant([[5.0, 6.0], [7.0, 8.0]])
        c = tf.matmul(a, b)
        print("\nMatrix multiplication result on GPU:")
        print(c)
        print("GPU test successful!")
except RuntimeError as e:
    print("\nGPU test failed with error:")
    print(e)