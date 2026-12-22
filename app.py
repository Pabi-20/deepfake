
from pathlib import Path

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps

# ---------------------------------
# 1. Project and model configuration
# ---------------------------------
ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "deepfake_mobilenet_160_retry1.keras"
IMG_SIZE = (160, 160)

# ---------------------------------
# 2. Configure the web page
# ---------------------------------
st.set_page_config(
    page_title="Deepfake Image Detector",
    page_icon="🔎",
    layout="centered",
)

st.title("🔎 Deepfake Image Detector")
st.write(
    "Upload an image to see your trained model's prediction "
    "and estimated class probabilities."
)

st.info(
    "This is an experimental AI classifier. Its predictions "
    "are estimates, not proof that an image is real or fake."
)

# ---------------------------------
# 3. Load the existing model
# ---------------------------------
@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}"
        )
    return tf.keras.models.load_model(MODEL_PATH)


try:
    model = load_model()
    st.success("Existing trained model loaded successfully.")
except Exception as error:
    st.error(f"Could not load the model: {error}")
    st.stop()

# ---------------------------------
# 4. Upload an image
# ---------------------------------
uploaded_file = st.file_uploader(
    "Choose an image",
    type=["jpg", "jpeg", "png"],
)

if uploaded_file is not None:
    try:
        image = Image.open(uploaded_file)
        image = ImageOps.exif_transpose(image).convert("RGB")

        st.subheader("Uploaded image")
        st.image(image, caption="Image to analyze", width="stretch")

        if st.button("Analyze image", type="primary"):
            with st.spinner("Analyzing image..."):
                # Resize to the model's input dimensions
                resized_image = image.resize(IMG_SIZE)

                # Convert pixels to a NumPy array
                image_array = np.asarray(
                    resized_image, dtype=np.float32
                )

                # MobileNetV2 preprocessing: pixels to [-1, 1]
                image_array = (
                    tf.keras.applications.mobilenet_v2.preprocess_input(
                        image_array
                    )
                )

                # Add batch dimension: (160, 160, 3) -> (1, 160, 160, 3)
                image_array = np.expand_dims(image_array, axis=0)

                # Predict using the existing model
                output = model.predict(image_array, verbose=0)
                real_probability = float(np.asarray(output).ravel()[0])

                # Model convention: 0 = fake, 1 = real
                fake_probability = 1.0 - real_probability

            st.subheader("Prediction result")

            if 0.40 <= real_probability <= 0.60:
                st.metric("Model prediction", "UNCERTAIN")
            elif real_probability > 0.60:
                st.metric("Model prediction", "REAL")
            else:
                st.metric("Model prediction", "FAKE")

            col1, col2 = st.columns(2)

            with col1:
                st.metric(
                    "Estimated real probability",
                    f"{real_probability * 100:.2f}%",
                )
                st.progress(real_probability)

            with col2:
                st.metric(
                    "Estimated fake probability",
                    f"{fake_probability * 100:.2f}%",
                )
                st.progress(fake_probability)

            st.caption(
                "Probabilities are model scores, not verified "
                "likelihoods. The model may make mistakes."
            )

    except Exception as error:
        st.error(f"Could not process this image: {error}")

st.divider()
st.caption("Project: Deepfake Detection using MobileNetV2")
