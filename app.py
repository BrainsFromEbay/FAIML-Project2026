"""Fashion item recognition GUI: compares our CNN and Linear SVM.
Run with: streamlit run app.py
"""
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image, ImageOps

from src.cnn_model import FashionCNN

BASE_DIR = Path(__file__).resolve().parent
RESULTS = BASE_DIR / "results"
CLASS_NAMES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
               "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]

st.set_page_config(page_title="Fashion Item Recognition", page_icon="👕", layout="centered")


STYLE = """
<style>
.block-container {max-width: 880px; padding-top: 3rem;}
h1 {color: #24365e; letter-spacing: -0.02em;}
[data-testid="stFileUploaderDropzone"] {border: 2px dashed #6b7fae; border-radius: 12px; padding: 1.5rem;}
/* result cards look like clothing tags */
.tag {background: #fff; color: #1d2433; border: 1px solid #cfd6e6; border-top: 8px solid #24365e;
      border-radius: 4px 4px 14px 14px; padding: 1rem; text-align: center; margin-bottom: 1rem;}
.tag::before {content: ""; display: block; width: 14px; height: 14px; margin: 0 auto .5rem;
              border: 2px solid #6b7fae; border-radius: 50%;}
.tag b {display: block; font-size: 1.7rem; color: #24365e;}
.tag span {font-size: .9rem; color: #566079;}
</style>
"""


def tag(model_name, label, note):
    st.markdown(f'<div class="tag"><span>{model_name}</span><b>{label}</b>'
                f'<span>{note}</span></div>', unsafe_allow_html=True)


@st.cache_resource  # load each model only once
def load_models():
    cnn = FashionCNN(num_classes=10)
    cnn.load_state_dict(torch.load(BASE_DIR / "models" / "cnn_fashion.pth",
                                   map_location="cpu", weights_only=True))
    cnn.eval()
    svm = joblib.load(BASE_DIR / "models" / "svm_model.joblib")
    return cnn, svm


def preprocess_image(image):
    """Make any picture look like Fashion-MNIST: 28x28, grayscale, black background."""
    # Put transparent areas on white
    image = image.convert("RGBA")
    white = Image.new("RGBA", image.size, "white")
    gray = Image.alpha_composite(white, image).convert("L")

    # A bright border means a light background, so invert the colours
    a = np.array(gray)
    border = np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]])
    if np.median(border) > 127:
        gray = ImageOps.invert(gray)

    # Pad to a square so the item is not stretched, then resize
    gray = ImageOps.pad(gray, (max(gray.size),) * 2, color=0)
    return gray.resize((28, 28))


def predict(processed):
    """Return CNN class probabilities and the SVM predicted class index."""
    cnn, svm = load_models()
    pixels = np.array(processed, dtype=np.float32) / 255.0

    # CNN input: (1, 1, 28, 28), values from -1 to 1
    x = torch.tensor(pixels * 2 - 1).reshape(1, 1, 28, 28)
    with torch.no_grad():
        probabilities = torch.softmax(cnn(x), dim=1)[0].numpy()

    # SVM input: 784 features, values from 0 to 1
    svm_index = int(svm.predict(pixels.reshape(1, 784))[0])
    return probabilities, svm_index


def show_prediction():
    uploaded_file = st.file_uploader("Upload an image", type=["png", "jpg", "jpeg"])
    if uploaded_file is None:
        st.info("Upload a picture of one clothing item on a plain background.")
        return

    try:
        image = Image.open(uploaded_file)
        processed = preprocess_image(image)
        probabilities, svm_index = predict(processed)
    except Exception as error:
        st.error(f"Could not process this image: {error}")
        return

    best = int(probabilities.argmax())
    col1, col2 = st.columns(2)
    with col1:
        st.image(image, caption="Your image", width=220)
    with col2:
        st.image(processed.resize((220, 220), Image.NEAREST),
                 caption="What the models see (28 × 28)", width=220)

    col1, col2 = st.columns(2)
    with col1:
        tag("CNN", CLASS_NAMES[best], f"{probabilities[best]:.1%} confidence")
    with col2:
        tag("Linear SVM", CLASS_NAMES[svm_index], "gives no probability")

    if best == svm_index:
        st.success("Both models agree.")
    else:
        st.warning("The models disagree. Check the CNN top 3 below.")

    st.subheader("CNN top 3")
    for i in probabilities.argsort()[::-1][:3]:
        st.progress(float(probabilities[i]),
                    text=f"{CLASS_NAMES[i]}: {probabilities[i]:.1%}")


def show_performance():
    st.subheader("Test set results (10,000 images)")
    st.dataframe(pd.read_csv(RESULTS / "model_comparison.csv"), hide_index=True)

    for column, name in zip(st.columns(2), ["CNN", "SVM"]):
        matrix = np.loadtxt(RESULTS / f"{name.lower()}_confusion_matrix.csv",
                            delimiter=",", dtype=int)
        fig, ax = plt.subplots()
        ax.imshow(matrix, cmap="Blues")
        ax.set_xticks(range(10), CLASS_NAMES, rotation=90)
        ax.set_yticks(range(10), CLASS_NAMES)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title(f"{name} confusion matrix")
        for (row, col), value in np.ndenumerate(matrix):
            ax.text(col, row, value, ha="center", va="center", fontsize=6,
                    color="white" if value > 500 else "black")
        column.pyplot(fig)
        plt.close(fig)

    st.subheader("CNN learning curves")
    col1, col2 = st.columns(2)
    col1.image(str(RESULTS / "cnn_loss_curve.png"))
    col2.image(str(RESULTS / "cnn_accuracy_curve.png"))


st.markdown(STYLE, unsafe_allow_html=True)
st.title("👕 Fashion Item Recognition")
st.write("Upload a photo of one clothing item and compare what our two models think it is.")
with st.sidebar:
    st.header("Categories we know")
    st.markdown("\n".join(f"- {name}" for name in CLASS_NAMES))
    st.caption("Best results: one item, centred, on a plain background.")
predict_tab, performance_tab = st.tabs(["Predict", "Model performance"])
with predict_tab:
    show_prediction()
with performance_tab:
    show_performance()