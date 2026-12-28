
import os
import time
import numpy as np
import torch
import torch.nn as nn
import joblib

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support
)

from load_dataset import load_dataset


# 1. Class names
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


# 2. Define the same CNN architecture used during training
class FashionCNN(nn.Module):

    def __init__(self):
        super(FashionCNN, self).__init__()

        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 10)
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)


# 3. Load the test dataset
print("Loading test dataset...")

_, _, _, _, X_test, y_test = load_dataset()

print("Test samples:", X_test.shape[0])


# 4. Create results folder
os.makedirs("results", exist_ok=True)


# 5. Evaluation function
def evaluate_model(model_name, y_true, y_pred, inference_time):

    accuracy = accuracy_score(y_true, y_pred)

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        average="macro",
        zero_division=0
    )

    print(f"\n{model_name} Test Results")
    print("------------------------------")
    print(f"Test accuracy: {accuracy * 100:.2f}%")
    print(f"Macro precision: {precision:.4f}")
    print(f"Macro recall: {recall:.4f}")
    print(f"Macro F1-score: {f1:.4f}")
    print(f"Inference time: {inference_time:.4f} seconds")

    print("\nClassification Report:")
    report = classification_report(
        y_true,
        y_pred,
        target_names=CLASS_NAMES,
        zero_division=0
    )
    print(report)

    matrix = confusion_matrix(y_true, y_pred)

    # Save classification report
    with open(
        f"results/{model_name.lower()}_test_report.txt",
        "w"
    ) as file:
        file.write(report)

    # Save confusion matrix
    np.savetxt(
        f"results/{model_name.lower()}_confusion_matrix.csv",
        matrix,
        delimiter=",",
        fmt="%d"
    )

    return {
        "Model": model_name,
        "Accuracy": accuracy,
        "Macro Precision": precision,
        "Macro Recall": recall,
        "Macro F1-score": f1,
        "Inference Time (seconds)": inference_time
    }


# 6. Evaluate SVM
print("\nLoading SVM model...")

svm_model = joblib.load("models/svm_model.joblib")

start_time = time.time()
svm_predictions = svm_model.predict(X_test)
svm_inference_time = time.time() - start_time

svm_results = evaluate_model(
    "SVM",
    y_test,
    svm_predictions,
    svm_inference_time
)


# 7. Evaluate CNN
print("\nLoading CNN model...")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

cnn_model = FashionCNN().to(device)

cnn_model.load_state_dict(
    torch.load(
        "models/cnn_model.pth",
        map_location=device
    )
)

cnn_model.eval()

# Reshape images from (10000, 784) to (10000, 1, 28, 28)
X_test_cnn = torch.tensor(
    X_test.reshape(-1, 1, 28, 28),
    dtype=torch.float32
).to(device)

start_time = time.time()

with torch.no_grad():
    outputs = cnn_model(X_test_cnn)
    cnn_predictions = torch.argmax(outputs, dim=1).cpu().numpy()

cnn_inference_time = time.time() - start_time

cnn_results = evaluate_model(
    "CNN",
    y_test,
    cnn_predictions,
    cnn_inference_time
)


# 8. Compare both models
print("\nFINAL MODEL COMPARISON")
print("==============================")

for result in [svm_results, cnn_results]:
    print(
        f"{result['Model']}: "
        f"Accuracy = {result['Accuracy'] * 100:.2f}%, "
        f"Macro F1 = {result['Macro F1-score']:.4f}"
    )

# Save comparison results
import csv

with open("results/model_comparison.csv", "w", newline="") as file:
    writer = csv.DictWriter(
        file,
        fieldnames=svm_results.keys()
    )
    writer.writeheader()
    writer.writerows([svm_results, cnn_results])

print("\nEvaluation completed successfully!")
print("Results saved in the results folder.")
