import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim

from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

from load_dataset import load_dataset
from cnn_model import FashionCNN

# Config
PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"

MODEL_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)

MODEL_PATH = MODEL_DIR / "cnn_fashion.pth"

BATCH_SIZE = 64
LEARNING_RATE = 0.001
NUM_EPOCHS = 20

SEED = 42

# Set the device to GPU if available, otherwise use CPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed(SEED)

# Dataset

class FashionDataset(Dataset):
    def __init__(self, images, labels, augment=False):

        self.images = torch.tensor(
            images.reshape(-1, 1, 28, 28),
            dtype=torch.float32
        )

        self.labels = torch.tensor(
            labels,
            dtype=torch.long
        )

        self.augment = augment

        self.augmentation = transforms.RandomAffine(
            degrees=5,
            translate=(0.05, 0.05),
            scale=(0.95, 1.05)
        )

        self.normalize = transforms.Normalize(
            mean=(0.5,),
            std=(0.5,)
        )

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):

        image = self.images[index]

        label = self.labels[index]

        if self.augment:
            image = self.augmentation(image)

        image = self.normalize(image)

        return image, label

# Load dataset

print("Loading dataset...")

(
    X_train,
    y_train,
    X_val,
    y_val,
    X_test,
    y_test
) = load_dataset()

print("Training samples:", len(X_train))
print("Validation samples:", len(X_val))
print("Test samples:", len(X_test))

# Create datasets and dataloaders

train_dataset = FashionDataset(
    X_train,
    y_train,
    augment=True
)

val_dataset = FashionDataset(
    X_val,
    y_val,
    augment=False
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

# Initialize CNN

model = FashionCNN(num_classes=10).to(device)

criterion = nn.CrossEntropyLoss()

optimizer = optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, NUM_EPOCHS)

print("\nTraining on:", device)

# Train and validate

history = {
    "train_loss": [],
    "train_accuracy": [],
    "val_loss": [],
    "val_accuracy": []
}

best_val_accuracy = -1.0

start_time = time.time()

# Training loop
for epoch in range(NUM_EPOCHS):

    model.train()

    train_loss = 0.0
    train_correct = 0
    train_total = 0

    for images, labels in train_loader:

        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        train_loss += loss.item() * labels.size(0)

        predictions = outputs.argmax(dim=1)

        train_correct += (
            predictions == labels
        ).sum().item()

        train_total += labels.size(0)

    avg_train_loss = train_loss / train_total

    train_accuracy = (
        100.00 * train_correct / train_total
    )

    model.eval()

    val_loss = 0.0
    val_correct = 0
    val_total = 0

    with torch.no_grad():

        for images, labels in val_loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)

            loss = criterion(outputs, labels)

            val_loss += loss.item() * labels.size(0)

            predictions = outputs.argmax(dim=1)

            val_correct += (
                predictions == labels
            ).sum().item()

            val_total += labels.size(0)

        avg_val_loss = val_loss / val_total

        val_accuracy = (
            100.00 * val_correct / val_total
        )

        history["train_loss"].append(avg_train_loss)
        history["train_accuracy"].append(train_accuracy)

        history["val_loss"].append(avg_val_loss)
        history["val_accuracy"].append(val_accuracy)

        print(
            f"Epoch [{epoch+1}/{NUM_EPOCHS}] "
            f"Train Loss: {avg_train_loss:.4f} "
            f"Train Accuracy: {train_accuracy:.2f}% "
            f"Val Loss: {avg_val_loss:.4f} "
            f"Val Accuracy: {val_accuracy:.2f}%"
        )

    if val_accuracy > best_val_accuracy:

        best_val_accuracy = val_accuracy

        torch.save(
            model.state_dict(),
            MODEL_PATH
        )

        print("Best model checkpoint updated.")

    scheduler.step()

training_time = time.time() - start_time

print("\nTraining completed")

print(f"Best validation accuracy: {best_val_accuracy:.2f}%")

print(f"Training time: {training_time:.2f} seconds")

print("Model saved to:", MODEL_PATH)

history["training_time"] = training_time
history["best_val_accuracy"] = best_val_accuracy

with open(
    RESULTS_DIR / "training_history.json",
    "w"
) as f:
    json.dump(history, f, indent=4
)

epochs = range(1, NUM_EPOCHS + 1)

plt.figure(figsize=(8, 5))

plt.plot(
    epochs,
    history["train_loss"],
    label="Train Loss"
)

plt.plot(
    epochs,
    history["val_loss"],
    label="Validation Loss"
)

plt.xlabel("Epochs")
plt.ylabel("Loss")

plt.title("CNN Training and Validation Loss")

plt.legend()
plt.grid(True)

plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "cnn_loss_curve.png"
)

plt.close()

plt.figure(figsize=(8, 5))

plt.plot(
    epochs,
    history["train_accuracy"],
    label="Train Accuracy"
)

plt.plot(
    epochs,
    history["val_accuracy"],
    label="Validation Accuracy"
)

plt.xlabel("Epochs")
plt.ylabel("Accuracy (%)")

plt.title("CNN Training and Validation Accuracy")

plt.legend()
plt.grid(True)

plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "cnn_accuracy_curve.png"
)

plt.close()

print("Training graphs saved.")