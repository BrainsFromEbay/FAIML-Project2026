# Dataset Information

## Dataset Name
Fashion-MNIST

## Dataset Source
https://github.com/zalandoresearch/fashion-mnist

## Dataset Description
Fashion-MNIST contains 70,000 grayscale images of clothing items divided into 10 categories. Each image has a size of 28 × 28 pixels.

## Dataset Splitting
The original training dataset contains 60,000 images. It was divided into:

- Training set: 51,000 images (85%)
- Validation set: 9,000 images (15%)

The official test dataset contains 10,000 images and was kept separate for final evaluation.

## Preprocessing
- Pixel values were converted to floating-point numbers.
- Pixel values were normalized from 0–255 to 0–1.
- Stratified sampling was used to maintain balanced classes.
- The same dataset splits will be used by both SVM and CNN models.

## Prepared Files
- `processed_data/fashion_mnist_splits.npz`
- `results/dataset_distribution.csv`

## Preparation Script
The dataset was prepared using `src/prepare_dataset.py`.
