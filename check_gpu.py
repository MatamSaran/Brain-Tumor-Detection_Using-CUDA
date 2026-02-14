import tensorflow as tf

# Check if TensorFlow can see the GPU
physical_devices = tf.config.list_physical_devices('GPU')
print(f"Num GPUs Available: {len(physical_devices)}")

if len(physical_devices) > 0:
    # Configure TensorFlow to use memory growth
    for gpu in physical_devices:
        tf.config.experimental.set_memory_growth(gpu, True)
    print("GPU is available and configured!")
    
    # Test GPU with a simple operation
    with tf.device('/GPU:0'):
        a = tf.constant([[1.0, 2.0], [3.0, 4.0]])
        b = tf.constant([[5.0, 6.0], [7.0, 8.0]])
        c = tf.matmul(a, b)
        print("Matrix multiplication result on GPU:")
        print(c.numpy())
else:
    print("No GPU found. Please check your installation.")