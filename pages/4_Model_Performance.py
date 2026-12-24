
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import json
from pathlib import Path

# =========================================
# PAGE CONFIGURATION
# =========================================

st.set_page_config(
    page_title="Model Performance | AquaPredict",
    page_icon="🎯",
    layout="wide"
)

# =========================================
# PROJECT PATHS
# =========================================

BASE_DIR = Path(__file__).resolve().parent.parent

METRICS_PATH = BASE_DIR / "results" / "metrics.json"
DATASET_PATH = BASE_DIR / "dataset" / "water_potability.csv"
MODEL_PATH = BASE_DIR / "model" / "knn_model.joblib"

# =========================================
# DARK NAVY AI THEME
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
    margin: 22px 0 15px 0;
}

.info-card {
    background: #0B1F38;
    border: 1px solid #164568;
    border-radius: 15px;
    padding: 22px;
    min-height: 190px;
}

.info-card h3 {
    color: #00D9FF;
    font-size: 19px;
}

.info-card p {
    color: #C5D8EA;
    line-height: 1.7;
}

.status {
    display: inline-block;
    padding: 7px 13px;
    background: #173750;
    color: #00D9FF;
    border-radius: 20px;
    font-size: 12px;
    font-weight: 700;
}

.metric-card {
    background: #0B1F38;
    border: 1px solid #164568;
    border-radius: 15px;
    padding: 20px;
    min-height: 125px;
}

.metric-label {
    color: #A8BED4;
    font-size: 14px;
}

.metric-value {
    color: #00D9FF;
    font-size: 26px;
    font-weight: 800;
    margin-top: 15px;
}

div[data-testid="stMetric"] {
    background: #0B1F38;
    border: 1px solid #164568;
    padding: 15px;
    border-radius: 12px;
}

footer {
    visibility: hidden;
}
</style>
""")

# =========================================
# LOAD METRICS
# =========================================

@st.cache_data
def load_metrics():

    if not METRICS_PATH.exists():
        return None

    try:
        with open(METRICS_PATH, "r") as file:
            return json.load(file)

    except (json.JSONDecodeError, OSError):
        return None


@st.cache_data
def load_dataset():

    if not DATASET_PATH.exists():
        return None

    return pd.read_csv(DATASET_PATH)


metrics_data = load_metrics()
df = load_dataset()

# =========================================
# VALIDATE METRICS
# =========================================

if metrics_data is None:

    st.error(
        "Model metrics could not be loaded. "
        "Please check results/metrics.json."
    )

    st.stop()


required_metrics = [
    "accuracy",
    "precision",
    "recall",
    "f1_score",
    "confusion_matrix"
]

missing_metrics = [
    item for item in required_metrics
    if item not in metrics_data
]

if missing_metrics:

    st.error(
        f"Missing evaluation metrics: {missing_metrics}"
    )

    st.stop()


# =========================================
# HEADER
# =========================================

st.markdown("""
<div class="page-title">
    Model <span class="gradient-text">Performance</span>
</div>

<div class="subtitle">
    Evaluate the performance of the KNN machine learning model.
</div>
""", unsafe_allow_html=True)


# =========================================
# MODEL INTRODUCTION
# =========================================

model_name = metrics_data.get(
    "model", "K-Nearest Neighbors"
)

st.html(f"""
<div class="info-card">
    <span class="status">MODEL EVALUATION MODULE</span>

    <h3>🎯 {model_name}</h3>

    <p>
        This section presents the actual evaluation results
        of the trained KNN classifier using the test dataset.
        Performance is measured through standard
        machine learning evaluation metrics.
    </p>

    <p>
        <b>Model Type:</b> Supervised Machine Learning
        &nbsp; | &nbsp;
        <b>Problem:</b> Binary Classification
    </p>
</div>
""")


# =========================================
# PERFORMANCE METRICS
# =========================================

st.markdown(
    '<div class="section-title">📊 Evaluation Metrics</div>',
    unsafe_allow_html=True
)

performance_metrics = [
    ("🎯 Accuracy", metrics_data["accuracy"]),
    ("🔍 Precision", metrics_data["precision"]),
    ("📈 Recall", metrics_data["recall"]),
    ("⚖️ F1-Score", metrics_data["f1_score"])
]

cols = st.columns(4)

for col, (label, value) in zip(
    cols, performance_metrics
):

    with col:

        st.html(f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">
                {value * 100:.2f}%
            </div>
        </div>
        """)


# =========================================
# CROSS VALIDATION SCORE
# =========================================

st.markdown(
    '<div class="section-title">🔬 Cross Validation</div>',
    unsafe_allow_html=True
)

cv_score = metrics_data.get(
    "cross_validation_macro_f1"
)

if cv_score is not None:

    st.metric(
        "Cross Validation Macro F1-Score",
        f"{cv_score * 100:.2f}%"
    )


# =========================================
# METRIC EXPLANATIONS
# =========================================

st.markdown(
    '<div class="section-title">🧠 Understanding Evaluation Metrics</div>',
    unsafe_allow_html=True
)

metric_info = [
    (
        "🎯 Accuracy",
        "Measures the proportion of all correct predictions."
    ),
    (
        "🔍 Precision",
        "Measures how many positive predictions were correct."
    ),
    (
        "📈 Recall",
        "Measures how many actual positive samples were identified."
    ),
    (
        "⚖️ F1-Score",
        "Represents the harmonic mean of precision and recall."
    )
]

cols = st.columns(2)

for i, (title, description) in enumerate(metric_info):

    with cols[i % 2]:

        st.html(f"""
        <div class="info-card">
            <h3>{title}</h3>
            <p>{description}</p>
        </div>
        """)


# =========================================
# CONFUSION MATRIX
# =========================================

st.markdown(
    '<div class="section-title">🔢 Confusion Matrix</div>',
    unsafe_allow_html=True
)

cm = metrics_data["confusion_matrix"]

if (
    isinstance(cm, list)
    and len(cm) == 2
    and all(isinstance(row, list) and len(row) == 2 for row in cm)
):

    cm_df = pd.DataFrame(
        cm,
        index=["Not Potable", "Potable"],
        columns=["Not Potable", "Potable"]
    )

    fig, ax = plt.subplots(figsize=(8, 5))

    fig.patch.set_facecolor("#0B1F38")
    ax.set_facecolor("#0B1F38")

    sns.heatmap(
        cm_df,
        annot=True,
        fmt="d",
        cmap="Blues",
        linewidths=1,
        linecolor="#164568",
        cbar=True,
        annot_kws={"size": 15, "weight": "bold"},
        ax=ax
    )

    ax.set_title(
        "KNN Confusion Matrix",
        color="white",
        fontsize=15,
        fontweight="bold",
        pad=15
    )

    ax.set_xlabel(
        "Predicted Label",
        color="white"
    )

    ax.set_ylabel(
        "Actual Label",
        color="white"
    )

    ax.tick_params(colors="white")

    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    # Confusion matrix values
    tn = cm[0][0]
    fp = cm[0][1]
    fn = cm[1][0]
    tp = cm[1][1]

    st.markdown("### Confusion Matrix Details")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("True Negative", tn)
    c2.metric("False Positive", fp)
    c3.metric("False Negative", fn)
    c4.metric("True Positive", tp)

else:

    st.warning("Confusion matrix format is invalid.")


# =========================================
# CLASSIFICATION REPORT
# =========================================

st.markdown(
    '<div class="section-title">📋 Classification Report</div>',
    unsafe_allow_html=True
)

if isinstance(cm, list) and len(cm) == 2 and all(
    isinstance(row, list) and len(row) == 2 for row in cm
):

    report_rows = []

    class_names = [
        "Not Potable",
        "Potable"
    ]

    for i, class_name in enumerate(class_names):

        true_positive = cm[i][i]

        false_positive = sum(
            cm[row][i] for row in range(2) if row != i
        )

        false_negative = sum(
            cm[i][col] for col in range(2) if col != i
        )

        support = sum(cm[i])

        precision = (
            true_positive / (true_positive + false_positive)
            if (true_positive + false_positive) > 0 else 0
        )

        recall = (
            true_positive / support
            if support > 0 else 0
        )

        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall) > 0 else 0
        )

        report_rows.append({
            "Class": class_name,
            "Precision": precision,
            "Recall": recall,
            "F1-Score": f1,
            "Support": support
        })

    report_df = pd.DataFrame(report_rows)

    st.dataframe(
        report_df.style.format({
            "Precision": "{:.2f}",
            "Recall": "{:.2f}",
            "F1-Score": "{:.2f}"
        }),
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "Class-wise metrics are calculated from the saved "
        "confusion matrix. Macro-average metrics above "
        "come directly from the model evaluation results."
    )


# =========================================
# BEST MODEL PARAMETERS
# =========================================

st.markdown(
    '<div class="section-title">⚙️ Best Model Parameters</div>',
    unsafe_allow_html=True
)

best_parameters = metrics_data.get(
    "best_parameters", {}
)

if best_parameters:

    parameter_rows = []

    for parameter, value in best_parameters.items():

        parameter_rows.append({
            "Parameter": parameter,
            "Best Value": str(value)
        })

    parameter_df = pd.DataFrame(parameter_rows)

    st.dataframe(
        parameter_df,
        use_container_width=True,
        hide_index=True
    )

else:

    st.info("Best model parameters are not available.")


# =========================================
# MODEL INFORMATION
# =========================================

st.markdown(
    '<div class="section-title">🤖 Model Information</div>',
    unsafe_allow_html=True
)

left, right = st.columns(2)

with left:

    dataset_records = (
        f"{len(df):,}"
        if df is not None else "Unavailable"
    )

    st.html(f"""
    <div class="info-card">
        <h3>🤖 Algorithm Details</h3>
        <p><b>Algorithm:</b> K-Nearest Neighbors</p>
        <p><b>Learning Type:</b> Supervised Learning</p>
        <p><b>Task:</b> Binary Classification</p>
        <p><b>Dataset:</b> Water Potability</p>
        <p><b>Dataset Records:</b> {dataset_records}</p>
        <p><b>Input Features:</b> 9</p>
    </div>
    """)

with right:

    model_status = (
        "Available"
        if MODEL_PATH.exists()
        else "Not Found"
    )

    st.html(f"""
    <div class="info-card">
        <h3>🔬 Evaluation Process</h3>
        <p>01 — Load trained KNN model</p>
        <p>02 — Load saved evaluation metrics</p>
        <p>03 — Read confusion matrix</p>
        <p>04 — Calculate class-wise metrics</p>
        <p>05 — Display performance results</p>
        <p><b>Saved Model:</b> {model_status}</p>
    </div>
    """)


# =========================================
# FOOTER
# =========================================

st.divider()

st.markdown("""
<p style="text-align:center;color:#7893AA;font-size:13px;">
    AquaPredict | KNN Model Performance Evaluation
</p>
""", unsafe_allow_html=True)
