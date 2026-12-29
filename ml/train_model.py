
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
)


# --------------------------------------------------
# 1. FILE PATHS AND CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = PROJECT_ROOT / "data" / "edi1_training_dataset_cleaned.csv"
MODEL_PATH = PROJECT_ROOT / "ml" / "model_bundle.joblib"

FEATURES = [
    "rps",
    "ip_entropy",
    "url_entropy",
    "iat_cv",
    "max_ip_share",
    "error_rate",
]

LABELS = [
    "Normal",
    "Flash_Crowd",
    "DDoS",
]

LABEL_MAPPING = {
    "Normal": "Normal",
    "Flash_Crowd": "Flash_Crowd",
    "DDoS_Attack": "DDoS",
}

NUMERIC_LABEL_MAPPING = {
    0: "Normal",
    1: "Flash_Crowd",
    2: "DDoS_Attack",
}


# --------------------------------------------------
# 2. LOAD AND VALIDATE DATASET
# --------------------------------------------------

def load_dataset():

    print("\nLoading training dataset...")

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    df = pd.read_csv(DATA_PATH)

    required_columns = FEATURES + ["label", "label_name"]

    missing_columns = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing CSV columns: {missing_columns}"
        )

    df = df[required_columns].copy()

    # Convert features to numeric.
    for feature in FEATURES:
        df[feature] = pd.to_numeric(
            df[feature],
            errors="coerce"
        )

    df["label"] = pd.to_numeric(
        df["label"],
        errors="coerce"
    )

    df["label_name"] = (
        df["label_name"].astype("string").str.strip()
    )

    original_rows = len(df)

    # Remove invalid rows.
    df = df.dropna(
        subset=FEATURES + ["label", "label_name"]
    ).copy()

    print(f"Invalid rows removed: {original_rows - len(df)}")

    if df.empty:
        raise ValueError("No valid rows remain in the dataset.")

    # Reject infinite feature values.
    if not np.isfinite(df[FEATURES].to_numpy(dtype=float)).all():
        raise ValueError("Infinite feature values found.")

    # Check numeric labels.
    if not df["label"].isin(NUMERIC_LABEL_MAPPING).all():
        raise ValueError(
            "Unexpected numeric labels found. "
            "Expected 0, 1 and 2."
        )

    # Check that numeric labels match label_name.
    for numeric_label, expected_name in NUMERIC_LABEL_MAPPING.items():

        rows = df["label"] == numeric_label

        if not (df.loc[rows, "label_name"] == expected_name).all():
            raise ValueError(
                f"Label mismatch for numeric label {numeric_label}."
            )

    # Convert dataset labels to project labels.
    unknown_labels = (
        set(df["label_name"].unique())
        - set(LABEL_MAPPING.keys())
    )

    if unknown_labels:
        raise ValueError(
            f"Unexpected text labels: {unknown_labels}"
        )

    df["target"] = df["label_name"].map(LABEL_MAPPING)

    if set(df["target"].unique()) != set(LABELS):
        raise ValueError(
            f"Dataset must contain all three classes: {LABELS}"
        )

    print("\nDataset loaded successfully.")
    print(f"Usable rows: {len(df)}")

    print("\nClass distribution:")
    print(df["target"].value_counts().reindex(LABELS))

    return df


# --------------------------------------------------
# 3. TRAIN RANDOM FOREST CLASSIFIER
# --------------------------------------------------

def train_classifier(X_train, y_train):

    print("\nTraining Random Forest...")

    random_forest = RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        min_samples_split=2,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )

    # Support different scikit-learn versions.
    try:
        calibrated_model = CalibratedClassifierCV(
            estimator=random_forest,
            method="sigmoid",
            cv=5,
        )

    except TypeError:
        calibrated_model = CalibratedClassifierCV(
            base_estimator=random_forest,
            method="sigmoid",
            cv=5,
        )

    calibrated_model.fit(X_train, y_train)

    print("Random Forest training complete.")
    print("Probability calibration complete.")

    return calibrated_model


# --------------------------------------------------
# 4. TRAIN ISOLATION FOREST
# --------------------------------------------------

def train_anomaly_detector(X_train):

    print("\nTraining Isolation Forest...")

    isolation_forest = IsolationForest(
        n_estimators=200,
        contamination="auto",
        random_state=42,
        n_jobs=-1,
    )

    isolation_forest.fit(X_train)

    print("Isolation Forest training complete.")

    return isolation_forest


# --------------------------------------------------
# 5. EVALUATE CLASSIFIER
# --------------------------------------------------

def evaluate_model(model, X_test, y_test):

    print("\n========== MODEL EVALUATION ==========")

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    print(f"\nAccuracy: {accuracy:.4f}")
    print(f"Accuracy percentage: {accuracy * 100:.2f}%")

    print("\nConfusion Matrix:")

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=LABELS,
    )

    print(matrix)

    print("\nClassification Report:")

    print(
        classification_report(
            y_test,
            predictions,
            labels=LABELS,
            zero_division=0,
        )
    )

    return accuracy


# --------------------------------------------------
# 6. SAVE MODEL BUNDLE
# --------------------------------------------------

def save_models(classifier, anomaly_detector, accuracy):

    print("\nSaving trained models...")

    model_bundle = {
        "classifier": classifier,
        "isolation_forest": anomaly_detector,
        "features": FEATURES,
        "labels": LABELS,
        "accuracy": accuracy,
    }

    joblib.dump(model_bundle, MODEL_PATH)

    print("\nModel bundle saved successfully!")
    print(f"Location: {MODEL_PATH}")


# --------------------------------------------------
# 7. MAIN PROGRAM
# --------------------------------------------------

def main():

    df = load_dataset()

    X = df[FEATURES]
    y = df["target"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    print("\nTraining samples:", len(X_train))
    print("Testing samples:", len(X_test))

    classifier = train_classifier(
        X_train,
        y_train,
    )

    anomaly_detector = train_anomaly_detector(
        X_train
    )

    accuracy = evaluate_model(
        classifier,
        X_test,
        y_test,
    )

    save_models(
        classifier,
        anomaly_detector,
        accuracy,
    )

    print("\n========== TRAINING FINISHED ==========")


if __name__ == "__main__":
    main()
