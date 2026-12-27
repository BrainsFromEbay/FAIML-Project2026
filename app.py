import streamlit as st
from PIL import Image

st.set_page_config(
    page_title="Fashion Item Recognition",
    page_icon="👕",
    layout="wide"
)

st.title("👕 Fashion Item Recognition")
st.write("Upload a clothing image to classify it.")

uploaded_file = st.file_uploader(
    "Upload an image",
    type=["png", "jpg", "jpeg"]
)

if uploaded_file is not None:
    image = Image.open(uploaded_file)

    grayscale_image = image.convert("L").resize((28, 28))

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Original Image")
        st.image(image, width=250)

    with col2:
        st.subheader("Processed Image (28 × 28)")
        st.image(grayscale_image.resize((224, 224)), width=250)

    if st.button("Predict"):
        st.info("Model integration is pending.")