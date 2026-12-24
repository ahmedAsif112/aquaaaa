
"""AquaPredict: reusable KNN prediction interface."""

from pathlib import Path

import joblib
import pandas as pd


MODEL_PATH = Path(__file__).parent / "knn_model.joblib"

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


def load_model():
    """Load the saved KNN pipeline."""

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Trained model not found: {MODEL_PATH}"
        )

    return joblib.load(MODEL_PATH)


def predict_potability(input_values):
    """
    Predict water potability from nine raw feature values.

    Accepts a dictionary or a list of nine values.
    Returns prediction class and readable label.
    """

    if isinstance(input_values, dict):

        missing = [
            feature for feature in FEATURE_COLUMNS
            if feature not in input_values
        ]

        if missing:
            raise ValueError(
                f"Missing input features: {missing}"
            )

        values = [
            input_values[feature]
            for feature in FEATURE_COLUMNS
        ]

    else:
        values = list(input_values)

    if len(values) != len(FEATURE_COLUMNS):
        raise ValueError(
            "Exactly nine water-quality values are required."
        )

    try:
        values = [float(value) for value in values]
    except (TypeError, ValueError):
        raise ValueError("All input values must be numeric.")

    input_df = pd.DataFrame(
        [values],
        columns=FEATURE_COLUMNS
    )

    model = load_model()

    prediction = int(model.predict(input_df)[0])

    return {
        "prediction": prediction,
        "label": (
            "Potable" if prediction == 1
            else "Not Potable"
        )
    }
