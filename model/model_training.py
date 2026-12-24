
"""Member 3: KNN training and model saving."""

from pathlib import Path
import json

import joblib
import pandas as pd

from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    train_test_split
)

MODEL_PATH = Path(__file__).parent / "knn_model.joblib"

PROJECT_ROOT = Path(__file__).parent.parent

METRICS_PATH = PROJECT_ROOT / "results" / "metrics.json"

FEATURE_COLUMNS = [
    "ph",
    "Hardness",
    "Solids",
    "Chloramines",
    "Sulfate",
    "Conductivity",
    "Organic_carbon",
    "Trihalomethanes",
    "Turbidity",
]

TARGET_COLUMN = "Potability"


def train_model(X_train, y_train):
    """Train KNN and select the best parameters using CV."""

    pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("knn", KNeighborsClassifier())
    ])

    param_grid = {
        "knn__n_neighbors": list(range(3, 52, 2)),
        "knn__weights": ["uniform", "distance"],
        "knn__metric": ["euclidean", "manhattan"]
    }

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    grid_search = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        scoring="f1_macro",
        cv=cv,
        n_jobs=-1
    )

    print("\n========== KNN MODEL TRAINING ==========")
    print("Testing KNN configurations...")

    grid_search.fit(X_train, y_train)

    best_model = grid_search.best_estimator_

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, MODEL_PATH)

    print("\nBest Parameters:", grid_search.best_params_)
    print("Best CV Macro F1:", grid_search.best_score_)
    print("Saved Model:", MODEL_PATH)

    return best_model, grid_search.best_score_, grid_search.best_params_


if __name__ == "__main__":

    # Load raw dataset
    dataset_path = (
        PROJECT_ROOT / "dataset" / "water_potability.csv"
    )

    df = pd.read_csv(dataset_path)

    X = df[FEATURE_COLUMNS].copy()
    y = df[TARGET_COLUMN].copy()

    # Same split settings as Member 2
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    # Train model
    model, cv_score, best_params = train_model(
        X_train,
        y_train
    )

    # Evaluate on untouched test data
    from model_evaluation import evaluate_model

    results = evaluate_model(model, X_test, y_test)

    # Prepare metrics for JSON
    metrics = {
        "model": "K-Nearest Neighbors",
        "best_parameters": best_params,
        "cross_validation_macro_f1": float(cv_score),
        "accuracy": float(results["accuracy"]),
        "precision": float(results["precision"]),
        "recall": float(results["recall"]),
        "f1_score": float(results["f1_score"]),
        "confusion_matrix": results["confusion_matrix"].tolist()
    }

    # Save metrics
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)

    with open(METRICS_PATH, "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=4)

    print("\nMetrics saved at:", METRICS_PATH)
    print("\nKNN TRAINING AND EVALUATION COMPLETED!")
