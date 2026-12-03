import json

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps

IMG_SIZE = (128, 128)
THRESHOLD = 70  # below this confidence (%), the result is shown as unsure

st.set_page_config(page_title="Plant Disease Detector", page_icon="🌱")
st.title("🌱 Plant Disease Detector")
st.write("Upload a close, clear photo of one leaf on a plain background.")


@st.cache_resource
def load_my_model():
    model = tf.keras.models.load_model("plant_model.h5", compile=False, safe_mode=False)
    with open("class_names.json") as f:
        class_names = json.load(f)
    return model, class_names


def pretty_name(label):
    plant, condition = label.split("___")
    plant = plant.replace("_", " ").strip()
    condition = condition.replace("_", " ").strip()
    return f"{plant}: {condition}"


def predict(image):
    img = image.resize(IMG_SIZE)
    batch = np.expand_dims(np.array(img, dtype="float32") / 255.0, axis=0)
    return model.predict(batch, verbose=0)[0]


model, class_names = load_my_model()

with st.expander("Supported plants and conditions"):
    for label in class_names:
        st.write(pretty_name(label))

uploaded_file = st.file_uploader("Choose a leaf image...", type=["jpg", "jpeg", "png", "webp"])

if uploaded_file is not None:
    try:
        # exif_transpose fixes sideways phone photos
        image = ImageOps.exif_transpose(Image.open(uploaded_file)).convert("RGB")
    except Exception:
        st.error("Could not read this image. Please try another file.")
        st.stop()

    st.image(image, caption="Uploaded Image", use_column_width=True)

    if st.button("Predict"):
        with st.spinner("Analyzing..."):
            probs = predict(image)

        top3 = np.argsort(probs)[::-1][:3]
        best = top3[0]
        confidence = float(probs[best]) * 100

        if confidence < THRESHOLD:
            st.warning("Not sure about this image. Try a clearer photo of a single leaf.")
        elif class_names[best].endswith("healthy"):
            st.success(f"**Prediction:** {pretty_name(class_names[best])}")
        else:
            st.error(f"**Prediction:** {pretty_name(class_names[best])}")

        st.subheader("Top 3 possibilities")
        for i in top3:
            score = float(probs[i])
            st.write(f"{pretty_name(class_names[i])}: {score * 100:.1f}%")
            st.progress(min(score, 1.0))

        st.caption("This AI result can be wrong. Confirm with an agriculture expert before treatment.")
