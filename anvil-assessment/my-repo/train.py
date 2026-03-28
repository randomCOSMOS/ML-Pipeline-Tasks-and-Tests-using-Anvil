import pandas as pd
from sklearn.metrics import accuracy_score

from preprocessing import (
    load_data,
    clean_data,
    split_features_labels,
    train_test_split_data,
    scale_features
)
from model_configuration import get_model


def train_pipeline(file_path, target_column):
    df = load_data(file_path)
    df = clean_data(df)

    X, y = split_features_labels(df, target_column)

    X_train, X_test, y_train, y_test = train_test_split_data(X, y)

    X_train, X_test = scale_features(X_train, X_test)

    model = get_model()

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)

    print(f"Accuracy: {accuracy:.4f}")

    return model, accuracy


if __name__ == "__main__":
    FILE_PATH = "./data/blood_cell_anomaly_detection.csv"
    TARGET_COLUMN = "anomaly_label"         

    train_pipeline(FILE_PATH, TARGET_COLUMN)