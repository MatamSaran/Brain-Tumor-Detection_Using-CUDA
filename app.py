import streamlit as st
import numpy as np
import tensorflow as tf
from PIL import Image
import keras.backend as K

# Title
st.title("🧠 Brain Tumor Detection")
st.markdown("Upload an MRI image to detect possible brain tumors using a deep learning model.")

# Configure TensorFlow to use GPU if available
physical_devices = tf.config.list_physical_devices('GPU')
if len(physical_devices) > 0:
    tf.config.experimental.set_memory_growth(physical_devices[0], True)
    st.sidebar.success(f"✅ Using GPU: {physical_devices[0].name}")
else:
    st.sidebar.warning("⚠️ using GPU ")

# Define the custom loss function that was used during training
def dice_coefficient(y_true, y_pred, smooth=1):
    y_true_f = K.flatten(y_true)
    y_pred_f = K.flatten(y_pred)
    intersection = K.sum(y_true_f * y_pred_f)
    return (2. * intersection + smooth) / (K.sum(y_true_f) + K.sum(y_pred_f) + smooth)

def dice_coefficient_loss(y_true, y_pred):
    return 1 - dice_coefficient(y_true, y_pred)

# Register both custom functions with Keras
tf.keras.utils.get_custom_objects().update({
    'dice_coefficient_loss': dice_coefficient_loss,
    'dice_coefficient': dice_coefficient
})

# Load your .keras model
@st.cache_resource
def load_model():
    return tf.keras.models.load_model("model.keras")

model = load_model()

# Upload section
uploaded_file = st.file_uploader("Choose an MRI image...", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    # Display uploaded image
    image = Image.open(uploaded_file).resize((256, 256))
    st.image(image, caption='Uploaded Image', use_container_width=True)

    # Predict button
    if st.button("🧠 Predict"):
        # Convert image to RGB if it's not already
        if image.mode != "RGB":
            image = image.convert("RGB")
            
        # Preprocess the image with correct dimensions
        img_array = np.array(image) / 255.0
        
        # Make sure the image has 3 channels (RGB)
        if len(img_array.shape) == 2:  # Grayscale image
            img_array = np.stack((img_array,) * 3, axis=-1)
        
        img_array = np.expand_dims(img_array, axis=0)  # Add batch dimension
        
        # Debug information
        st.write(f"Input shape: {img_array.shape}")

        prediction = model.predict(img_array)

        st.subheader("Prediction Result:")
        st.write(f"Prediction shape: {prediction.shape}")
        
        # Handle the prediction based on its shape and type
        if isinstance(prediction, np.ndarray):
            if len(prediction.shape) == 4:  # Segmentation mask
                # Display the segmentation mask as an image
                mask = prediction[0, :, :, 0]  # Get the first batch, first channel
                
                # Create two columns for side-by-side display
                col1, col2 = st.columns(2)
                
                with col1:
                    st.subheader("Original Image")
                    st.image(image, use_container_width=True)
                
                with col2:
                    st.subheader("Tumor Segmentation")
                    st.image(mask, use_container_width=True)
                
                # Calculate tumor probability
                tumor_percentage = np.mean(mask) * 100
                st.write(f"Tumor probability: {tumor_percentage:.2f}%")
                
                # Provide interpretation with multiple thresholds
                if tumor_percentage > 5:
                    st.error("⚠️ High probability of tumor detected. Please consult a medical professional immediately.")
                elif tumor_percentage > 0.5:
                    st.warning("⚠️ Potential tumor indicators detected. Medical consultation recommended.")
                else:
                    st.success("✅ No significant tumor indicators detected.")
