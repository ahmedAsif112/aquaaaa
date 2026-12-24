import json
from pathlib import Path

import pandas as pd
import streamlit as st


# =========================================
# PROJECT PATHS
# =========================================

PROJECT_ROOT = Path(__file__).parent.parent

DATASET_PATH = PROJECT_ROOT / "dataset" / "water_potability.csv"
METRICS_PATH = PROJECT_ROOT / "results" / "metrics.json"


# =========================================
# PAGE CONFIGURATION
# =========================================

st.set_page_config(
    page_title="AquaPredict | Dashboard",
    page_icon="💧",
    layout="wide"
)


# =========================================
# CUSTOM STYLING
# =========================================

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
    padding-top: 3rem;
    max-width: 1400px;
}

.dashboard-title {
    font-size: 36px;
    font-weight: 800;
    color: white;
}

.gradient-text {
    background: linear-gradient(90deg, #00D9FF, #2684FF);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.dashboard-subtitle {
    color: #A8BED4;
    font-size: 16px;
    margin-bottom: 25px;
}

.metric-card {
    background: linear-gradient(110deg, #0B2948, #0D3655);
    border: 1px solid #087EA4;
    border-radius: 14px;
    padding: 20px;
    min-height: 125px;
}

.metric-label {
    color: #A8BED4;
    font-size: 14px;
}

.metric-value {
    color: #00D9FF;
    font-size: 30px;
    font-weight: 800;
    margin-top: 8px;
}

.section-heading {
    color: #00D9FF;
    font-size: 22px;
    font-weight: 750;
    margin-top: 25px;
    margin-bottom: 15px;
}

.info-card {
    background: #0B2948;
    border: 1px solid #164568;
    border-radius: 14px;
    padding: 22px;
    margin-bottom: 15px;
}

.info-card h3 {
    color: #00D9FF;
}

.info-card p {
    color: #C5E9F8;
    line-height: 1.7;
}

div.stButton > button {
    background: linear-gradient(90deg, #00C8E8, #1677FF);
    color: #041426;
    border: none;
    border-radius: 10px;
    font-weight: 750;
    min-height: 45px;
}

footer {
    visibility: hidden;
}
</style>
""")


# =========================================
# LOAD DATASET
# =========================================

@st.cache_data
def load_dataset():

    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATASET_PATH}"
        )

    return pd.read_csv(DATASET_PATH)


# =========================================
# LOAD MODEL METRICS
# =========================================

def load_metrics():

    if not METRICS_PATH.exists():
        return None

    with open(METRICS_PATH, "r", encoding="utf-8") as file:
        return json.load(file)


# =========================================
# LOAD PROJECT DATA
# =========================================

try:
    df = load_dataset()
    metrics = load_metrics()

except Exception as error:
    st.error(f"Unable to load project data: {error}")
    st.stop()


# =========================================
# HEADER
# =========================================

st.markdown("""
<div class="dashboard-title">
    Welcome to <span class="gradient-text">AquaPredict</span> 💧
</div>

<div class="dashboard-subtitle">
    Water Quality Prediction System Using Machine Learning
</div>
""", unsafe_allow_html=True)


# =========================================
# PROJECT INTRODUCTION
# =========================================

st.html("""
<div class="info-card">
    <h3>💧 About AquaPredict</h3>

    <p>
        AquaPredict is a machine-learning based water
        potability classification project. It analyzes
        nine water-quality parameters and uses a trained
        K-Nearest Neighbors (KNN) model to classify
        water samples as Potable or Not Potable.
    </p>

    <p>
        The system provides an educational interface
        for exploring water-quality data and understanding
        machine-learning predictions.
    </p>
</div>
""")


# =========================================
# DATASET STATISTICS
# =========================================

total_samples = len(df)
total_features = len([
    col for col in df.columns if col != "Potability"
])

target_counts = df["Potability"].value_counts()

potable_samples = int(target_counts.get(1, 0))
not_potable_samples = int(target_counts.get(0, 0))


# =========================================
# MODEL STATISTICS
# =========================================

accuracy = (
    metrics.get("accuracy", 0)
    if metrics else None
)

best_parameters = (
    metrics.get("best_parameters", {})
    if metrics else {}
)

best_k = best_parameters.get("knn__n_neighbors", "N/A")
best_metric = best_parameters.get("knn__metric", "N/A")
best_weights = best_parameters.get("knn__weights", "N/A")


# =========================================
# OVERVIEW METRIC CARDS
# =========================================

st.markdown(
    '<div class="section-heading">📊 Project Overview</div>',
    unsafe_allow_html=True
)

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.html(f"""
    <div class="metric-card">
        <div class="metric-label">Total Samples</div>
        <div class="metric-value">{total_samples:,}</div>
    </div>
    """)

with col2:
    st.html(f"""
    <div class="metric-card">
        <div class="metric-label">Input Features</div>
        <div class="metric-value">{total_features}</div>
    </div>
    """)

with col3:
    st.html(f"""
    <div class="metric-card">
        <div class="metric-label">Potable Samples</div>
        <div class="metric-value">{potable_samples:,}</div>
    </div>
    """)

with col4:
    st.html(f"""
    <div class="metric-card">
        <div class="metric-label">Not Potable Samples</div>
        <div class="metric-value">{not_potable_samples:,}</div>
    </div>
    """)


# =========================================
# MODEL PERFORMANCE
# =========================================

st.markdown(
    '<div class="section-heading">🤖 Model Performance</div>',
    unsafe_allow_html=True
)

if metrics:

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "KNN Test Accuracy",
            f"{accuracy * 100:.2f}%"
        )

    with col2:
        st.metric(
            "Macro F1 Score",
            f"{metrics['f1_score'] * 100:.2f}%"
        )

    with col3:
        st.metric(
            "CV Macro F1",
            f"{metrics['cross_validation_macro_f1'] * 100:.2f}%"
        )

    st.html(f"""
    <div class="info-card">
        <h3>🏆 Best KNN Configuration</h3>
        <p>
            <b>Algorithm:</b> K-Nearest Neighbors<br>
            <b>Number of Neighbors:</b> {best_k}<br>
            <b>Distance Metric:</b> {best_metric}<br>
            <b>Weighting:</b> {best_weights}
        </p>
    </div>
    """)

else:

    st.warning(
        "Model metrics not found. Run model_training.py first."
    )


# =========================================
# DATASET DISTRIBUTION
# =========================================

st.markdown(
    '<div class="section-heading">📈 Water Potability Distribution</div>',
    unsafe_allow_html=True
)

distribution = pd.DataFrame({
    "Water Classification": [
        "Not Potable",
        "Potable"
    ],
    "Number of Samples": [
        not_potable_samples,
        potable_samples
    ]
})

col1, col2 = st.columns(2)

with col1:

    st.markdown("#### Sample Distribution")

    st.bar_chart(
        distribution.set_index("Water Classification"),
        y="Number of Samples"
    )

with col2:

    st.markdown("#### Dataset Percentages")

    if total_samples > 0:

        st.write(
            f"**Not Potable:** "
            f"{not_potable_samples / total_samples * 100:.2f}%"
        )

        st.progress(
            not_potable_samples / total_samples
        )

        st.write(
            f"**Potable:** "
            f"{potable_samples / total_samples * 100:.2f}%"
        )

        st.progress(
            potable_samples / total_samples
        )


# =========================================
# MODEL INPUT FEATURES
# =========================================

st.markdown(
    '<div class="section-heading">🧪 Water Quality Parameters</div>',
    unsafe_allow_html=True
)

feature_columns = [
    "ph",
    "Hardness",
    "Solids",
    "Chloramines",
    "Sulfate",
    "Conductivity",
    "Organic_carbon",
    "Trihalomethanes",
    "Turbidity"
]

feature_names = {
    "ph": "pH",
    "Hardness": "Hardness",
    "Solids": "Solids",
    "Chloramines": "Chloramines",
    "Sulfate": "Sulfate",
    "Conductivity": "Conductivity",
    "Organic_carbon": "Organic Carbon",
    "Trihalomethanes": "Trihalomethanes",
    "Turbidity": "Turbidity"
}

feature_cols = st.columns(3)

for index, feature in enumerate(feature_columns):

    with feature_cols[index % 3]:

        if feature in df.columns:

            st.markdown(
                f"**{feature_names[feature]}**"
            )

            st.caption(
                f"Dataset average: {df[feature].mean():.2f}"
            )


# =========================================
# NAVIGATION
# =========================================

st.markdown(
    '<div class="section-heading">🚀 Explore AquaPredict</div>',
    unsafe_allow_html=True
)

col1, col2 = st.columns(2)

with col1:

    st.markdown("""
    <div class="info-card">
        <h3>🔍 Water Quality Prediction</h3>
        <p>
            Enter nine water-quality measurements and
            receive a classification from the trained KNN model.
        </p>
    </div>
    """, unsafe_allow_html=True)

    if st.button(
        "Open Prediction Page",
        use_container_width=True
    ):
        st.switch_page("pages/2_Prediction.py")


with col2:

    st.markdown("""
    <div class="info-card">
        <h3>📊 Dataset Analysis</h3>
        <p>
            Explore the dataset, understand water-quality
            measurements and examine statistical information.
        </p>
    </div>
    """, unsafe_allow_html=True)

    if st.button(
        "Open Dataset Analysis",
        use_container_width=True
    ):
        st.switch_page("pages/3_Dataset_Analysis.py")


# =========================================
# FOOTER
# =========================================

st.divider()

st.markdown("""
<p style="text-align:center; color:#7893AA; font-size:13px;">
    AquaPredict | Water Quality Prediction Using Machine Learning
    <br>
    Educational and Research Project
</p>
""", unsafe_allow_html=True)