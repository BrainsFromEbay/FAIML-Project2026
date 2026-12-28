# Import required libraries
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

import torch
from torchvision import datasets,transforms

from sklearn .svm import LinearSVC
from sklearn.metrics import(
    accuracy_score,
    classification_report,
    confusion_matrix
    )
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# Checking successful import
print("Libraries imported successfully!")
print("Ready to build linear SVM model.")

#Loading Fashion_MNIST 

print("\nLoading Fashion-MNIST dataset...")

train_dataset = datasets.FashionMNIST(
    root = './data',
    train = True,
    download = True,
    transform = transforms.ToTensor()
)
test_dataset = datasets.FashionMNIST(
    root = './data',
    train = False,
    download = True,
    transform = transforms.ToTensor()
)
print("Fashion-MNIST dataset loaded successfully!")

print("Training samples:",len(train_dataset))
print("Testing samples:",len(test_dataset))

#Step3 : Image Processing
print("\nStarting image preprocessing")

# Converting training images into NumPy arrays
X_train = train_dataset.data.numpy()
y_train = train_dataset.targets.numpy()

# Converting testing images into NumPy arrays
X_test = test_dataset.data.numpy()
y_test = test_dataset.targets.numpy()

# Flatten images from 28x28 into 784 features
X_train = X_train.reshape(X_train.shape[0], -1)
X_test = X_test.reshape(X_test.shape[0], -1)

# Normalize pixel values between 0 and 1
X_train = X_train.astype(np.float32) / 255.0
X_test = X_test.astype(np.float32) / 255.0

print("Image preprocessing completed!")
print("Training data shape:", X_train.shape)
print("Testing data shape:", X_test.shape)

# Builiding and Train Linear SVM
print("\nBuiding Linear SVM model")
#Creating Linear SVM pipline
svm_model = LinearSVC(
    C = 1.0,
    max_iter = 1000,
    dual = "auto",
    random_state = 42
)

print("Linear SVM model created successfully!")
#Trainning the model
print("\nTraining Linear SVM model")
svm_model.fit(X_train[:10000], y_train[:10000])
print("\nModel training completed successfully!")

# STEP5: Model EVALUATION
# Model Evaluation
print("\nEvaluating Linear SVM model")

# Predicting test dataset
y_pred = svm_model.predict(X_test)

# Calculating accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\nModel Evaluation Completed!")
print("Linear SVM Accuracy: " + str(accuracy * 100) + "%")

#STEP6 :CLASSIFICATION REPORT
print("\nGenerating Classification Report")

report = classification_report(y_test,y_pred)
print("\nClassification Report:")
print(report)

#STEP: CONFUDION MATRIX
print("\nGenerating Confusion Matrix")

#Calculating confusion matrix
cm = confusion_matrix(y_test, y_pred)

#Displaying confusion matrix
plt.figure(figsize = (10,8))
sns.heatmap(
    cm,
    annot = True,
    fmt = "d",
    cmap = "Blues"
)
plt.title("Fashoion MNIST - Linear SVM Confsuion Matrix")
plt.xlabel("Predicted Labels")
plt.ylabel("Actual Labels")
#Saving confusin matrix
plt.savefig("confusion_matrix.png")
#Displaying confusion matrix
plt.show(block = True)
print("\nConfusion Matrix generated successfully!")

#STEP8 : SAVING THE TRAINED SVM MODEL

import joblib

#Saving the trained SVM model
joblib.dump(svm_model, "fashion_svm_model.pkl")
print("Model saved successfully!")

#Verify that the model is saved
loaded_model = joblib.load("fashion_svm_model.pkl")
print("Model loaded successfully!")

