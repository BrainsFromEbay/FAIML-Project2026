import time
import torch
import torch.nn as nn
import torch.optim as optim

from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import accuracy_score, classification_report

import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.load_dataset import load_dataset

# 1. Load dataset
X_train, y_train, X_val, y_val, X_test, y_test = load_dataset()

# 2. Convert data to PyTorch tensors
X_train = torch.tensor(
    X_train.reshape(-1, 1, 28, 28), dtype=torch.float32
)
y_train = torch.tensor(y_train, dtype=torch.long)

X_val = torch.tensor(
    X_val.reshape(-1, 1, 28, 28), dtype=torch.float32
)
y_val = torch.tensor(y_val, dtype=torch.long)


# 3. Create DataLoader
train_dataset = TensorDataset(X_train, y_train)
val_dataset = TensorDataset(X_val, y_val)

train_loader = DataLoader(
    train_dataset, batch_size=128, shuffle=True
)
val_loader = DataLoader(
    val_dataset, batch_size=128
)


# 4. Create custom CNN model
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


# 5. Set up training
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

model = FashionCNN().to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

epochs = 10

print("Training CNN model...")
start_time = time.time()

# 6. Train model
for epoch in range(epochs):

    model.train()
    running_loss = 0

    for images, labels in train_loader:

        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        running_loss += loss.item()

    # Validation
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in val_loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            predictions = torch.argmax(outputs, dim=1)

            total += labels.size(0)
            correct += (predictions == labels).sum().item()

    val_accuracy = 100 * correct / total

    print(
        f"Epoch [{epoch+1}/{epochs}] "
        f"Loss: {running_loss/len(train_loader):.4f} "
        f"Validation Accuracy: {val_accuracy:.2f}%"
    )


# 7. Calculate training time
training_time = time.time() - start_time

print("\nCNN Training Completed!")
print(f"Training time: {training_time:.2f} seconds")
print(f"Validation accuracy: {val_accuracy:.2f}%")


# 8. Detailed validation report
model.eval()

all_predictions = []
all_labels = []

with torch.no_grad():
    for images, labels in val_loader:

        images = images.to(device)

        outputs = model(images)
        predictions = torch.argmax(outputs, dim=1)

        all_predictions.extend(predictions.cpu().numpy())
        all_labels.extend(labels.numpy())

print("\nValidation Classification Report:")
print(classification_report(all_labels, all_predictions))


# 9. Save model
torch.save(
    model.state_dict(),
    "models/cnn_model.pth"
)

print("Model saved successfully!")