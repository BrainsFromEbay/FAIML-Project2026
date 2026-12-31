# Fashion Item REcognition

Course project for HDD5040 Foundations of Artificial Intelligence and Machine Learning. We classify 28x28 clothing images from Fashion-MNIST into 10 categories, compare a linear SVM with a CNN and demonstrate these both in a Streamlit app

## Installation

Requires Python 3.12 or newer.

```bash
git clone https://github.com/BrainsFromEbay/FAIML-Project2026
cd FAIML-Project2026
python -m venv .venv
```

Activate the environment:

```bash
.venv\Scripts\activate         # Windows
source .venv/bin/activate      # macOS / Linux
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

## Running the application

The models are included, so training the models is not necessary for the app to run.

```bash
streamlit run app.py
```

Upload a picture of one clothing item (preferably one that matches the classes listed down below). For example a trench coat (still a coat but longer) might be hard for the model to recognize. 

The app shows the 28x28 image, the predictions of both models and the CNN's top 3 classes.

A second tab shows the precomputed test results, model comparison metrics, confusion matrices and CNN learning curves. These results are loaded from saved files and are not calculated from the uploaded image.

To classify a single image from the command line:

```bash
python src/cnn_predict.py
```

NOTE: After using the command above, the program needs the image path WITHOUT "" or ''

## Dataset

The prepared split is included. To recreate it, run from the project folder:

```bash
git clone https://github.com/zalandoresearch/fashion-mnist
python src/prepare_dataset.py
```
Trained and evaluated on **Fashion-MNIST** (Zalando Research https://github.com/zalandoresearch/fashion-mnist). Includes 70,000 grayscale images, 28x28 pixels and 10 classes (T-shirt/top, Trousers, Pullover, Dress, Coat, Sandal, Shirt, Sneaker, Bag, Ankle boot)

| Split | Images | Origin |
| --- | --- | --- |
| Training | 51,000 | 85% of the official training set |
| Validation | 9,000 | 15% of the official training set |
| Test | 10,000 | official test set |

## Training and evaluation

Run all commands from the project folder.

```bash
python src/train_svm.py          # trains the SVM, saves models/svm_model.joblib
python src/cnn_train.py          # trains the CNN, saves models/cnn_fashion.pth
python src/evaluate_models.py    # evaluates both on the test set, saves to results/
```

Training overwrites the saved model files.

## Models
**Linear SVM:** `LinearSVC` (C = 1.0, max. 5,000 iterations) on the 784 pixel values.

**CNN** (`src/cnn_model.py`, 421,834 trainable parameters):

| Layer | Output size |
| --- | --- |
| Input | 1 × 28 × 28 |
| Conv 3×3, batch norm, ReLU, max pool | 32 × 14 × 14 |
| Conv 3×3, batch norm, ReLU, max pool | 64 × 7 × 7 |
| Fully connected, ReLU, dropout 0.3 | 128 |
| Fully connected | 10 |

Training settings: Adam (learning rate 0.001), cosine annealing, batch size 64, 20 epochs (might actually change to 10 since 20 takes way too long), cross entropy loss. INputs are scaled to [-1, 1]. Training images are randomly rotated and scaled. The epoch with the best validation accucary is saved.

## Results
 
| Metric | Linear SVM | CNN |
| --- | ---: | ---: |
| Validation accuracy | 85.72% | 93.39% |
| Test accuracy | 83.98% | 92.86% |
| Macro precision (test) | 0.8374 | 0.9281 |
| Macro recall (test) | 0.8398 | 0.9286 |
| Macro F1-score (test) | 0.8375 | 0.9280 |
| Training time | 39 s | 2,209 s |
| Inference time, 10,000 images | 0.11 s | 3.83 s |

Times depend on the computer used. The CNN is clearly more accurate while the SVM is a lot faster to train and run. 

## Project structure

```
app.py                   Streamlit application
requirements.txt         Dependencies
.streamlit/
    config.toml          Streamlit theme configuration
src/
    prepare_dataset.py   Creates the data split
    load_dataset.py      Loads the data split
    train_svm.py         SVM training
    cnn_model.py         CNN architecture
    cnn_train.py         CNN training
    cnn_predict.py       CNN prediction for one image
    evaluate_models.py   Test set evaluation and comparison
models/                  Trained models
processed_data/          Data split
results/                 Metrics, confusion matrices and learning curves
data/                    Dataset description
experiments/             Experiment log
```

## Team

| Member | Role |
| --- | --- |
| Khusbu | GUI develpoment with Streamlit and model integration |
| Jere | CNN implementation and training |
| Prashansa | Dataset preparation, preprocessing, splitting, and experiment coordination |
| Amrit | Traditional ML model (Linear SVM) implementation and training |
