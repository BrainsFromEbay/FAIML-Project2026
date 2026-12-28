

import numpy as np

def load_dataset():

    # Load the prepared dataset
    with np.load(
        "processed_data/fashion_mnist_splits.npz",
        allow_pickle=False
    ) as data:

        X_train = data["X_train"]
        y_train = data["y_train"]

        X_val = data["X_val"]
        y_val = data["y_val"]

        X_test = data["X_test"]
        y_test = data["y_test"]

    return X_train, y_train, X_val, y_val, X_test, y_test


if __name__ == "__main__":

    X_train, y_train, X_val, y_val, X_test, y_test = load_dataset()

    print("Dataset loaded successfully!")

    print("Training:", X_train.shape, y_train.shape)
    print("Validation:", X_val.shape, y_val.shape)
    print("Testing:", X_test.shape, y_test.shape)

    print("Pixel range:", X_train.min(), "to", X_train.max())
