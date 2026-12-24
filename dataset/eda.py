
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt


# ==========================================
# 1. FILE PATHS
# ==========================================

DATA_PATH = Path(__file__).parent / "water_potability.csv"

OUTPUT_DIR = Path(__file__).parent / "eda_outputs"


# ==========================================
# 2. LOAD DATASET
# ==========================================

def load_dataset(path: Path = DATA_PATH) -> pd.DataFrame:

    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}"
        )

    return pd.read_csv(path)


# ==========================================
# 3. BASIC DATASET INFORMATION
# ==========================================

def basic_information(df):

    print("\n========== DATASET INFORMATION ==========")

    print("\nDataset Shape:")
    print(df.shape)

    print("\nColumn Names:")
    print(df.columns.tolist())

    print("\nData Types:")
    print(df.dtypes)

    print("\nFirst Five Rows:")
    print(df.head())


# ==========================================
# 4. MISSING VALUES
# ==========================================

def missing_value_analysis(df):

    print("\n========== MISSING VALUES ==========")

    missing = df.isnull().sum()

    print(missing)

    print("\nTotal Missing Values:")
    print(missing.sum())

    missing.to_csv(OUTPUT_DIR / "missing_values.csv")


# ==========================================
# 5. DUPLICATE ANALYSIS
# ==========================================

def duplicate_analysis(df):

    print("\n========== DUPLICATES ==========")

    duplicates = df.duplicated().sum()

    print("Duplicate Rows:", duplicates)


# ==========================================
# 6. DESCRIPTIVE STATISTICS
# ==========================================

def descriptive_analysis(df):

    print("\n========== DESCRIPTIVE STATISTICS ==========")

    print(df.describe())

    df.describe().to_csv(
        OUTPUT_DIR / "descriptive_statistics.csv"
    )


# ==========================================
# 7. POTABILITY DISTRIBUTION
# ==========================================

def potability_analysis(df):

    print("\n========== POTABILITY DISTRIBUTION ==========")

    if "Potability" not in df.columns:
        raise ValueError("Potability column not found!")

    counts = df["Potability"].value_counts(dropna=False)

    print(counts)

    print("\nPotability Percentages:")
    print(df["Potability"].value_counts(normalize=True) * 100)

    counts.plot(
        kind="bar",
        title="Water Potability Distribution",
        xlabel="Potability (0 = Not Potable, 1 = Potable)",
        ylabel="Number of Samples",
        rot=0
    )

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "potability_distribution.png"
    )

    plt.close()


# ==========================================
# 8. FEATURE DISTRIBUTION
# ==========================================

def feature_distribution(df):

    print("\n========== FEATURE DISTRIBUTIONS ==========")

    features = df.select_dtypes(include="number").columns.tolist()

    features = [
        column for column in features
        if column != "Potability"
    ]

    for feature in features:

        plt.figure(figsize=(8, 5))

        plt.hist(
            df[feature].dropna(),
            bins=30,
            edgecolor="black"
        )

        plt.title(f"Distribution of {feature}")
        plt.xlabel(feature)
        plt.ylabel("Frequency")

        plt.tight_layout()

        plt.savefig(
            OUTPUT_DIR / f"{feature}_distribution.png"
        )

        plt.close()


# ==========================================
# 9. CORRELATION ANALYSIS
# ==========================================

def correlation_analysis(df):

    print("\n========== FEATURE CORRELATION ==========")

    correlation = df.corr(numeric_only=True)

    print(correlation)

    plt.figure(figsize=(11, 8))

    plt.imshow(correlation, cmap="coolwarm")

    plt.colorbar()

    plt.xticks(
        range(len(correlation.columns)),
        correlation.columns,
        rotation=90
    )

    plt.yticks(
        range(len(correlation.columns)),
        correlation.columns
    )

    plt.title("Water Quality Feature Correlation")

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "correlation_heatmap.png"
    )

    plt.close()


# ==========================================
# 10. MAIN FUNCTION
# ==========================================

def main():

    OUTPUT_DIR.mkdir(exist_ok=True)

    df = load_dataset()

    basic_information(df)

    missing_value_analysis(df)

    duplicate_analysis(df)

    descriptive_analysis(df)

    potability_analysis(df)

    feature_distribution(df)

    correlation_analysis(df)

    print("\n================================")
    print("EDA COMPLETED SUCCESSFULLY!")
    print("Results saved in:", OUTPUT_DIR)
    print("================================")


if __name__ == "__main__":
    main()
