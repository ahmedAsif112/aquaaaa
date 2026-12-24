
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path


# =========================================
# PAGE CONFIGURATION
# =========================================

st.set_page_config(
    page_title="Dataset Analysis | AquaPredict",
    page_icon="📊",
    layout="wide"
)


# =========================================
# DATASET LOADING
# =========================================

BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_PATH = BASE_DIR / "dataset" / "water_potability.csv"

st.html("""
<style>
.stApp {
    background: linear-gradient(135deg, #061426, #091B32);
    color: #F1F5F9;
}

[data-testid="stSidebar"] {
    background: #07172B;
    border-right: 1px solid #164568;
}

.block-container {
    padding-top: 4rem;
    max-width: 1450px;
}

.page-title {
    font-size: 34px;
    font-weight: 800;
    color: white;
}

.gradient-text {
    background: linear-gradient(90deg, #00D9FF, #2684FF);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.subtitle {
    color: #A8BED4;
    font-size: 15px;
    margin-bottom: 25px;
}

.section-title {
    color: #00D9FF;
    font-size: 21px;
    font-weight: 750;
    margin: 20px 0 15px 0;
}

.metric-card, .analysis-card {
    background: #0B1F38;
    border: 1px solid #164568;
    border-radius: 14px;
    padding: 20px;
    margin-bottom: 12px;
}

.metric-label {
    color: #A8BED4;
    font-size: 14px;
}

.metric-value {
    color: #00D9FF;
    font-size: 23px;
    font-weight: 800;
    margin-top: 12px;
}

.analysis-card h3 {
    color: #00D9FF;
}

.analysis-card p {
    color: #A8BED4;
    line-height: 1.7;
}

div[data-testid="stDataFrame"] {
    border: 1px solid #164568;
    border-radius: 10px;
}

footer {
    visibility: hidden;
}
</style>
""")


# =========================================
# HEADER
# =========================================

st.markdown("""
<div class="page-title">
    Dataset <span class="gradient-text">Analysis</span>
</div>

<div class="subtitle">
    Explore, understand and analyze the Water Potability dataset.
</div>
""", unsafe_allow_html=True)


# =========================================
# LOAD ACTUAL DATASET
# =========================================

@st.cache_data
def load_dataset(path):
    return pd.read_csv(path)


if not DATASET_PATH.exists():

    st.error(f"Dataset file not found: {DATASET_PATH}")
    st.info(
        "Please make sure water_potability.csv exists "
        "inside the dataset folder."
    )
    st.stop()


try:
    df = load_dataset(DATASET_PATH)

except Exception as error:
    st.error(f"Unable to load dataset: {error}")
    st.stop()


# =========================================
# DATASET VALIDATION
# =========================================

required_columns = [
    "ph",
    "Hardness",
    "Solids",
    "Chloramines",
    "Sulfate",
    "Conductivity",
    "Organic_carbon",
    "Trihalomethanes",
    "Turbidity",
    "Potability"
]

missing_columns = [
    column for column in required_columns
    if column not in df.columns
]

if missing_columns:
    st.error(f"Missing dataset columns: {missing_columns}")
    st.stop()


# =========================================
# INTRODUCTION
# =========================================

st.html("""
<div class="analysis-card">
    <h3>📊 Water Potability Dataset Exploration</h3>
    <p>
        This section provides an overview of the Kaggle Water
        Potability dataset. Explore missing values, feature
        distributions and relationships between water-quality
        parameters using the actual dataset.
    </p>
</div>
""")


# =========================================
# DATASET OVERVIEW
# =========================================

st.markdown(
    '<div class="section-title">📁 Dataset Overview</div>',
    unsafe_allow_html=True
)

overview = [
    ("📄 Dataset", "Water Potability"),
    ("🧪 Features", str(len(df.columns) - 1)),
    ("🎯 Target", "Potability"),
    ("📊 Records", f"{len(df):,}")
]

cols = st.columns(4)

for col, (label, value) in zip(cols, overview):
    with col:
        st.html(f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
        </div>
        """)


# =========================================
# DATASET INFORMATION
# =========================================

st.markdown(
    '<div class="section-title">🧬 Dataset Information</div>',
    unsafe_allow_html=True
)

left, right = st.columns(2)

with left:
    st.html("""
    <div class="analysis-card">
        <h3>📋 Dataset Details</h3>
        <p><b>Dataset Name:</b> Water Potability</p>
        <p><b>Source:</b> Kaggle</p>
        <p><b>Problem Type:</b> Binary Classification</p>
        <p><b>Input Features:</b> 9</p>
        <p><b>Target Variable:</b> Potability</p>
        <p><b>Algorithm:</b> K-Nearest Neighbors</p>
    </div>
    """)

with right:
    st.html("""
    <div class="analysis-card">
        <h3>🎯 Target Classes</h3>
        <p><b>Class 0:</b> Not Potable</p>
        <p><b>Class 1:</b> Potable</p>
        <p>
            The target variable represents the classification
            of water samples in the dataset.
        </p>
    </div>
    """)


# =========================================
# DATASET PREVIEW
# =========================================

st.markdown(
    '<div class="section-title">👀 Dataset Preview</div>',
    unsafe_allow_html=True
)

st.dataframe(df.head(10), use_container_width=True)


# =========================================
# MISSING VALUES ANALYSIS
# =========================================

st.markdown(
    '<div class="section-title">🔍 Missing Values Analysis</div>',
    unsafe_allow_html=True
)

missing = df.isnull().sum()
missing_percent = (missing / len(df)) * 100

missing_df = pd.DataFrame({
    "Missing Values": missing,
    "Missing Percentage (%)": missing_percent.round(2)
})

missing_df = missing_df[missing_df["Missing Values"] > 0]

if missing_df.empty:
    st.success("No missing values found in the dataset.")

else:
    st.dataframe(missing_df, use_container_width=True)

    fig, ax = plt.subplots(figsize=(10, 4))

    missing_df["Missing Values"].plot(
        kind="bar",
        ax=ax
    )

    ax.set_title("Missing Values by Feature")
    ax.set_xlabel("Features")
    ax.set_ylabel("Number of Missing Values")
    ax.tick_params(axis="x", rotation=35)

    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


# =========================================
# POTABILITY DISTRIBUTION
# =========================================

st.markdown(
    '<div class="section-title">📊 Potability Class Distribution</div>',
    unsafe_allow_html=True
)

class_counts = df["Potability"].value_counts().sort_index()

class_names = {
    0: "Not Potable",
    1: "Potable"
}

class_df = pd.DataFrame({
    "Class": [
        class_names.get(index, str(index))
        for index in class_counts.index
    ],
    "Samples": class_counts.values
})

class_df["Percentage (%)"] = (
    class_df["Samples"] / len(df) * 100
).round(2)

st.dataframe(class_df, use_container_width=True)

fig, ax = plt.subplots(figsize=(8, 4))

ax.bar(
    class_df["Class"],
    class_df["Samples"]
)

ax.set_title("Water Potability Distribution")
ax.set_xlabel("Potability Class")
ax.set_ylabel("Number of Samples")

fig.tight_layout()
st.pyplot(fig)
plt.close(fig)


# =========================================
# STATISTICAL SUMMARY
# =========================================

st.markdown(
    '<div class="section-title">📐 Statistical Summary</div>',
    unsafe_allow_html=True
)

st.dataframe(
    df.describe().round(2),
    use_container_width=True
)


# =========================================
# CORRELATION ANALYSIS
# =========================================

st.markdown(
    '<div class="section-title">🔗 Feature Correlation Analysis</div>',
    unsafe_allow_html=True
)

correlation = df.corr(numeric_only=True)

fig, ax = plt.subplots(figsize=(11, 7))

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    linewidths=0.5,
    ax=ax
)

ax.set_title("Water Quality Feature Correlation")

fig.tight_layout()
st.pyplot(fig)
plt.close(fig)


# =========================================
# FOOTER
# =========================================

st.divider()

st.markdown("""
<p style="text-align:center;color:#7893AA;font-size:13px;">
    AquaPredict | Dataset Analysis Module
</p>
""", unsafe_allow_html=True)
    