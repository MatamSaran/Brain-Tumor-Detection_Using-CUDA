# Configure TensorFlow to use GPU if available
physical_devices = tf.config.list_physical_devices('GPU')
if len(physical_devices) > 0:
    tf.config.experimental.set_memory_growth(physical_devices[0], True)
    st.sidebar.success(f"✅ Using GPU: {physical_devices[0].name}")
else:
    st.sidebar.warning("⚠️ No GPU found, using CPU instead")