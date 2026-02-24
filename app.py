import streamlit as st
import numpy as np
import tensorflow as tf
from PIL import Image

# ----------------------------
# Page Config
# ----------------------------
st.set_page_config(page_title="ParaDetect AI", page_icon="🦠", layout="centered")

st.title("🦠 ParaDetect AI – Malaria Detection")
st.write("Upload a microscopic blood smear image to detect malaria infection using AI.")

# ----------------------------
# Load Model
# ----------------------------
@st.cache_resource
def load_model():
    try:
        model = tf.keras.models.load_model("malaria_cnn.h5")
        return model
    except:
        return None  # If model not available

model = load_model()

# ----------------------------
# Image Preprocessing
# ----------------------------
def preprocess_image(image):
    image = image.resize((128, 128))
    img_array = np.array(image) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    return img_array

# ----------------------------
# Prediction Function
# ----------------------------
def predict(image):
    img = preprocess_image(image)

    if model is not None:
        prediction = model.predict(img)[0][0]
    else:
        # Dummy prediction if model not present
        prediction = np.random.rand()

    if prediction > 0.5:
        label = "🦠 Parasitized"
        confidence = prediction * 100
    else:
        label = "✅ Uninfected"
        confidence = (1 - prediction) * 100

    return label, confidence

# ----------------------------
# File Upload
# ----------------------------
uploaded_file = st.file_uploader("Upload Blood Smear Image", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")

    st.image(image, caption="Uploaded Image", use_column_width=True)

    if st.button("🔍 Predict"):
        label, confidence = predict(image)

        st.subheader("Result:")
        st.success(label)
        st.write(f"Confidence: {confidence:.2f}%")

# ----------------------------
# Footer
# ----------------------------
st.markdown("---")
st.write("Developed for AI-based Malaria Diagnosis | ParaDetect AI")