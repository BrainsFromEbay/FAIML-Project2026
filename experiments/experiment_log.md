# Experiment Log

## Project
Fashion Item Recognition Application

## Dataset
Fashion-MNIST

## Models
1. Support Vector Machine (SVM)
2. Convolutional Neural Network (CNN)

## Dataset Split
- Training samples: 51,000
- Validation samples: 9,000
- Testing samples: 10,000

## Experiment Records

### SVM

- Model status: Completed
- Architecture: Linear Support Vector Machine (LinearSVC)
- Regularisation parameter (C): 1.0
- Maximum iterations: 5,000
- Random state: 42
- Training samples: 51,000
- Validation samples: 9,000
- Training accuracy: Not recorded
- Validation accuracy: 85.72%
- Test accuracy: 83.98%
- Training time: 39.42 seconds
- Test macro precision: 0.8374
- Test macro recall: 0.8398
- Test macro F1-score: 0.8375
- Inference time: 0.0110 seconds

**Notes:**

The Linear SVM achieved 85.72% validation accuracy and 83.98% test accuracy. It performed well on most fashion categories but had more difficulty recognising Shirt images.

### CNN

- Model status: Completed
- Architecture: Two convolution blocks (batch norm, ReLU, max pooling), the two fully connected layers with dropout 0.3
- Training epochs: 20
- Training accuracy: final epoch, augmented data 93.02%
- Validation accuracy: 93.39%
- Test accuracy: 92.86%
- Training time: 2209.02 seconds

### Final Test Evaluation

Both models were evaluated using the same independent
test dataset containing 10,000 images.

| Metric | SVM | CNN |
|---|---:|---:|
| Test Accuracy | 83.98% | 92.86% |
| Macro Precision | 0.8374 | 0.9281 |
| Macro Recall | 0.8398 | 0.9286 |
| Macro F1-score | 0.8375 | 0.9280 |
| Training Time (seconds) | 39.42 | 2209.02 |
| Inference Time (seconds) | 0.011 | 3.83 |
The CNN achieved better test performance than the SVM. It had higher accuracy, precision, recall and F1-score. However, the CNN required more training time and inference time.
The evaluation was completed successfully.