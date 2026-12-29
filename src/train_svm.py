
import sys
import time
from pathlib import Path

import joblib
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, classification_report

# Find the main project folder
PROJECT_PATH = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_PATH))

from src.load_dataset import load_dataset

# Load the prepared dataset
X_train, y_train, X_val, y_val, X_test, y_test = load_dataset()

# Create the SVM model
svm_model = LinearSVC(
    C=1.0,
    max_iter=5000,
    random_state=42
)

# Train the model
print("Training SVM model...")
start_time = time.time()

svm_model.fit(X_train, y_train)

training_time = time.time() - start_time

# Evaluate using validation data
val_predictions = svm_model.predict(X_val)
val_accuracy = accuracy_score(y_val, val_predictions)

print("\nSVM Training Completed!")
print("Training time:", round(training_time, 2), "seconds")
print("Validation accuracy:", round(val_accuracy * 100, 2), "%")

print("\nValidation Classification Report:")
print(classification_report(y_val, val_predictions))

# Save the trained model
model_path = PROJECT_PATH / "models" / "svm_model.joblib"
joblib.dump(svm_model, model_path)

print("\nModel saved to:", model_path)
