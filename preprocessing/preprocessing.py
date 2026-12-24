
"""Member 2: Data preprocessing pipeline for AquaPredict."""

from pathlib import Path

import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline


# ==========================================
# 1. FEATURE AND TARGET COLUMNS
# ==========================================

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


# ==========================================
# 2. FILE PATHS
# ==========================================

PREPROCESSOR_PATH = (
    Path(__file__).parent / "preprocessor.joblib"
)


# ==========================================
# 3. LOAD DATASET
# ==========================================

def load_data(path: str | Path) -> pd.DataFrame:
    """Load and validate the raw dataset."""

    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    df = pd.read_csv(path)

    required_columns = FEATURE_COLUMNS + [TARGET_COLUMN]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    return df


# ==========================================
# 4. PREPROCESSING
# ==========================================

def prepare_data(
    df: pd.DataFrame,
    save_path: str | Path = PREPROCESSOR_PATH
):
    """Split, impute, scale and save preprocessing pipeline."""

    # Separate input features and target
    X = df[FEATURE_COLUMNS].copy()
    y = df[TARGET_COLUMN].copy()

    # Check target values
    if y.isna().any():
        raise ValueError("Target column contains missing values.")

    if not y.isin([0, 1]).all():
        raise ValueError("Potability must contain only 0 and 1.")

    # Split data into training and testing
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    # Create preprocessing pipeline
    preprocessor = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    # Fit on training data only
    X_train_scaled = preprocessor.fit_transform(X_train)

    # Transform test data using training statistics
    X_test_scaled = preprocessor.transform(X_test)

    # Save fitted preprocessing pipeline
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(preprocessor, save_path)

    # Display results
    print("\n========== PREPROCESSING RESULTS ==========")

    print("Original Dataset:", df.shape)

    print("Training Samples:", len(X_train))
    print("Testing Samples:", len(X_test))

    print("Training Features:", X_train_scaled.shape)
    print("Testing Features:", X_test_scaled.shape)

    print("\nMissing Values Before Imputation:")
    print(X_train.isna().sum())

    print("\nMissing Values After Imputation:")
    print(pd.DataFrame(
        X_train_scaled,
        columns=FEATURE_COLUMNS
    ).isna().sum().sum())

    print("\nTraining Class Distribution:")
    print(y_train.value_counts())

    print("\nTesting Class Distribution:")
    print(y_test.value_counts())

    print("\nPreprocessor saved at:", save_path)

    print("\nPREPROCESSING COMPLETED SUCCESSFULLY!")

    return (
        X_train_scaled,
        X_test_scaled,
        y_train,
        y_test,
        preprocessor
    )


# ==========================================
# 5. RUN PREPROCESSING
# ==========================================

if __name__ == "__main__":

    dataset_path = (
        Path(__file__).parent.parent
        / "dataset"
        / "water_potability.csv"
    )

    df = load_data(dataset_path)

    prepare_data(df)
