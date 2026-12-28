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
- Inference time: 0.0140 seconds

**Notes:**

The Linear SVM achieved 85.72% validation accuracy and 83.98% test accuracy. It performed well on most fashion categories but had more difficulty recognising Shirt images.

### CNN

- Model status: Completed
- Architecture: Custom CNN with two convolutional layers, ReLU activation, max pooling, dropout and fully connected layers.
- Training epochs: 10
- Training accuracy: Not recorded
- Validation accuracy: 92.67%
- Test accuracy: Not evaluated yet
- Training time: 140.19 seconds
- Macro precision: 0.93
- Macro recall: 0.93
- Macro F1-score: 0.93

**Notes:**

The custom CNN achieved 92.67% validation accuracy. It performed better than the Linear SVM on the validation dataset. The CNN also achieved higher macro precision, recall and F1-score. However, its training time was longer than the SVM.
### Final Test Evaluation

Both models were evaluated using the same independent
test dataset containing 10,000 images.

| Metric | SVM | CNN |
|---|---:|---:|
| Test Accuracy | 83.98% | 91.57% |
| Macro Precision | 0.8374 | 0.9156 |
| Macro Recall | 0.8398 | 0.9157 |
| Macro F1-score | 0.8375 | 0.9145 |
| Training Time (seconds) | 39.42 | 140.19 |
| Inference Time (seconds) | 0.0140 | 0.9416 |
The CNN achieved better test performance than the SVM. It had higher accuracy, precision, recall and F1-score. However, the CNN required more training time and inference time.
The evaluation was completed successfully.