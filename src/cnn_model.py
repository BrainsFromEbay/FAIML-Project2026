import torch.nn as nn

# Our own CNN for 28x28 grayscale images, 10 classes
class FashionCNN(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()

        # Block 1: 1-> 32 channels
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)

        # Block 2: 32 -> 64 channels
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)

        # Halves height and width: 28 -> 14 -> 7
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        # Classifier on the flattened feature maps
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, num_classes)

        # Returns raw class scores; softmax is applied outside
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.3)

    def forward(self, x):
        x = self.pool(self.relu(self.bn1(self.conv1(x))))
        x = self.pool(self.relu(self.bn2(self.conv2(x))))

        x = x.flatten(start_dim=1)

        x = self.dropout(self.relu(self.fc1(x)))
        x = self.fc2(x)

        return x