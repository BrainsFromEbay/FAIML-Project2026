import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns
import numpy as np
import os

# I really hope you have a GPU, otherwise good luck
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

batch_size = 64
learning_rate = 0.001
num_epochs = 10

torch.manual_seed(42)
os.makedirs("CNN/results", exist_ok=True)

# Fashion-MNIST classes
classes = [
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

# Training transformations
transform = transforms.Compose([
    transforms.RandomAffine(
        degrees=10,
        translate=(0.1, 0.1),
        scale=(0.9, 1.1)
    ),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

# Validation and testing transformations
transform_test = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

# Load the Fashion-MNIST training dataset
train_dataset_aug = datasets.FashionMNIST(
    root="./data",
    train=True,
    transform=transform,
    download=True
)

train_dataset_eval = datasets.FashionMNIST(
    root="./data",
    train=True,
    transform=transform_test,
    download=True
)

# Load the Fashion-MNIST test dataset
test_dataset = datasets.FashionMNIST(
    root="./data",
    train=False,
    transform=transform_test,
    download=True
)

indices = np.arange(len(train_dataset_aug))
labels = train_dataset_aug.targets.numpy()

train_indices, val_indices = train_test_split(
    indices,
    test_size=0.15,
    stratify=labels,
    random_state=42
)

train_subset = Subset(train_dataset_aug, train_indices)
val_subset = Subset(train_dataset_eval, val_indices)

train_loader = DataLoader(
    dataset=train_subset,
    batch_size=batch_size,
    shuffle=True
)

val_loader = DataLoader(
    dataset=val_subset,
    batch_size=batch_size,
    shuffle=False
)

test_loader = DataLoader(
    dataset=test_dataset,
    batch_size=batch_size,
    shuffle=False
)

# Define the CNN model
class SimpleCNN(nn.Module):
    # A simple Convolutional Neural network for Fashion-MNIST classification
    # It consists of two conlvolutional layers and two fully connected layers
    # Dropout for regularization
    def __init__(self):
        super(SimpleCNN, self).__init__()

        self.conv1 = nn.Conv2d(1, 16, 3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, 3, padding=1)

        self.pool = nn.MaxPool2d(2, 2)

        self.fc1 = nn.Linear(32 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, 10)

        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.25)

    def forward(self, x):
        x = self.pool(self.relu(self.conv1(x)))
        x = self.pool(self.relu(self.conv2(x)))

        x = x.view(x.size(0), -1)

        x = self.dropout(self.relu(self.fc1(x)))
        x = self.fc2(x)

        return x

model = SimpleCNN().to(device)

# Load existing model to avoid retraining every time
if os.path.exists("CNN/cnn_fashion.pth"):
    model.load_state_dict(torch.load("CNN/cnn_fashion.pth", map_location=device))
    model.eval()
    print("Loaded saved model")
    TRAIN = False
else:
    TRAIN = True

# Training loop
if TRAIN:
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    train_losses = []
    val_losses = []

    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0

        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        avg_loss = running_loss / len(train_loader)
        train_losses.append(avg_loss)

        # Evaluate on validation set
        model.eval()
        val_loss = 0.0
        val_correct = 0

        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(device)
                labels = labels.to(device)

                outputs = model(images)
                val_loss += criterion(outputs, labels).item()
                val_correct += (outputs.argmax(1) == labels).sum().item()

        val_losses.append(val_loss / len(val_loader))
        val_accuracy = 100 * val_correct / len(val_subset)

        print(f"Epoch [{epoch+1}/{num_epochs}], Loss: {avg_loss:.4f}, Val Loss: {val_losses[-1]:.4f}, Val Accuracy: {val_accuracy:.2f}%")

    torch.save(model.state_dict(), "CNN/cnn_fashion.pth")
    print("Model saved to CNN/cnn_fashion.pth")

# Evaluate on test set
if TRAIN:
    model.eval()
    correct = 0
    total = 0
    all_labels = []
    all_predictions = []

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            _, predicted = torch.max(outputs, 1)

            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            all_labels.extend(labels.cpu().tolist())
            all_predictions.extend(predicted.cpu().tolist())

    accuracy = 100 * correct / total
    print(f"Test Accuracy: {accuracy:.2f}%")

    # Precision, recall, F1-score and confusion matrix
    print(classification_report(all_labels, all_predictions,
                                target_names=classes, digits=4))

    plt.figure(figsize=(10, 8))
    sns.heatmap(confusion_matrix(all_labels, all_predictions), annot=True, fmt="d",
                cmap="Blues", xticklabels=classes, yticklabels=classes)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Confusion Matrix (Test Set)")
    plt.tight_layout()
    plt.savefig("CNN/results/confusion_matrix.png")
    plt.close()

# Training loss visualization
if TRAIN:
    plt.plot(train_losses, label="Training Loss")
    plt.plot(val_losses, label="Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training Loss Curve")
    plt.legend()
    plt.savefig("CNN/results/loss_curve.png")
    plt.show()