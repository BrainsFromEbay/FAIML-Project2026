import os
import sys
import csv
import numpy as np
from sklearn.model_selection import train_test_split

# Dataset paths
DATA_PATH = "fashion-mnist/data/fashion"
UTILS_PATH = "fashion-mnist/utils"

# Fashion-MNIST class names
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

# Create output folders
os.makedirs("processed_data", exist_ok=True)
os.makedirs("results", exist_ok=True)

# Load Fashion-MNIST dataset
sys.path.append(UTILS_PATH)
import mnist_reader

X_original, y_original = mnist_reader.load_mnist(
    DATA_PATH, kind="train"
)

X_test_original, y_test = mnist_reader.load_mnist(
    DATA_PATH, kind="t10k"
)

# Verify dataset dimensions
assert X_original.shape == (60000, 784)
assert X_test_original.shape == (10000, 784)

print("Dataset loaded successfully!")

# Normalize pixel values between 0 and 1
X_original = X_original.astype(np.float32) / 255.0
X_test = X_test_original.astype(np.float32) / 255.0

# Split training data into training and validation
X_train, X_val, y_train, y_val = train_test_split(
    X_original,
    y_original,
    test_size=0.15,
    random_state=42,
    stratify=y_original
)

# Save the three datasets
np.savez_compressed(
    "processed_data/fashion_mnist_splits.npz",
    X_train=X_train,
    y_train=y_train,
    X_val=X_val,
    y_val=y_val,
    X_test=X_test,
    y_test=y_test
)

# Save dataset class distribution
with open(
    "results/dataset_distribution.csv",
    "w",
    newline=""
) as file:

    writer = csv.writer(file)

    writer.writerow([
        "Class ID",
        "Fashion Category",
        "Training",
        "Validation",
        "Testing"
    ])

    for class_id, class_name in enumerate(CLASS_NAMES):

        writer.writerow([
            class_id,
            class_name,
            np.sum(y_train == class_id),
            np.sum(y_val == class_id),
            np.sum(y_test == class_id)
        ])

# Display results
print("\nDATASET PREPARATION COMPLETED")
print("Training samples:", len(X_train))
print("Validation samples:", len(X_val))
print("Testing samples:", len(X_test))
print("Image features:", X_train.shape[1])
print("Pixel range:", X_train.min(), "to", X_train.max())

print("\nFiles saved successfully!")