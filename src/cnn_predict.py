from pathlib import Path
import numpy as np

import torch
from PIL import Image, ImageOps
from torchvision import transforms

from cnn_model import FashionCNN

# Config

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = PROJECT_ROOT / "models" / "cnn_fashion.pth"

CLASS_NAMES = [
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot"
]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load the trained model

def load_model(model_path=MODEL_PATH):

    model_path = Path(model_path)

    if not model_path.exists():
        raise FileNotFoundError(f"Model file '{model_path}' not found.")

    model = FashionCNN(num_classes=10).to(device)
    
    state_dict = torch.load(
        model_path,
        map_location=device,
        weights_only=True
    )

    model.load_state_dict(state_dict)

    model.eval()

    return model

# Preprocess image

def preprocess_image(image):

    if isinstance(image, (str, Path)):
        image = Image.open(image)

    image = image.convert("L")

    if np.array(image).mean() > 127:
        image = ImageOps.invert(image)

    transform = transforms.Compose([
        transforms.Resize((28, 28)),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])

    return transform(image).unsqueeze(0)

def predict_image(image, model):
    image_tensor = preprocess_image(image).to(device)

    model.eval()

    with torch.no_grad():
        outputs = model(image_tensor)
        probabilities = torch.softmax(outputs, dim=1)
        confidence, prediction = torch.max(probabilities, dim=1)

    predicted_class = CLASS_NAMES[prediction.item()]

    confidence_percentage = confidence.item() * 100

    return predicted_class, confidence_percentage

if __name__ == "__main__":
    model = load_model()

    print("CNN model loaded successfully.")

    image_path = input("Enter the path to the image: ")

    predicted_class, confidence = predict_image(image_path, model)

    print(f"\nPrediction: {predicted_class}")

    print(f"Confidence: {confidence:.2f}%")