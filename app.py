
import streamlit as st
import pandas as pd
import json
from pathlib import Path

# =========================================
# PAGE CONFIGURATION
# =========================================

st.set_page_config(
    page_title="AquaPredict | AI Water Quality",
    page_icon="💧",
    layout="wide",
    initial_sidebar_state="expanded",
)

# =========================================
# PROJECT PATHS
# =========================================

BASE_DIR = Path(__file__).resolve().parent

DATASET_PATH = BASE_DIR / "dataset" / "water_potability.csv"
METRICS_PATH = BASE_DIR / "results" / "metrics.json"
MODEL_PATH = BASE_DIR / "model" / "knn_model.joblib"


# =========================================
# LOAD DATASET
# =========================================

@st.cache_data
def load_dataset():

    if not DATASET_PATH.exists():
        return None

    return pd.read_csv(DATASET_PATH)


# =========================================
# LOAD MODEL METRICS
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


# =========================================
# DASHBOARD PAGE
# =========================================

def dashboard():

    df = load_dataset()
    metrics_data = load_metrics()

    # =====================================
    # CUSTOM DARK NAVY AI THEME
    # =====================================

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

    [data-testid="stSidebar"] * {
        color: #E2F3FF;
    }

    .block-container {
        padding-top: 4rem;
        padding-bottom: 2rem;
        max-width: 1500px;
    }

    .main-heading {
        font-size: 36px;
        font-weight: 800;
        color: #FFFFFF;
        margin-bottom: 4px;
    }

    .gradient-text {
        background: linear-gradient(90deg, #00D9FF, #2684FF);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }

    .subtitle {
        color: #A8BED4;
        font-size: 16px;
    }

    .hero {
        background: linear-gradient(115deg, #0B2948, #075078);
        border: 1px solid #087EA4;
        border-radius: 20px;
        padding: 32px;
        margin: 25px 0;
    }

    .hero h1 {
        color: white;
        font-size: 30px;
        margin-bottom: 8px;
    }

    .hero h2 {
        color: #00D9FF;
        font-size: 25px;
        margin-top: 0;
    }

    .hero p {
        color: #C5E9F8;
        font-size: 16px;
        line-height: 1.8;
    }

    .section-title {
        color: #00D9FF;
        font-size: 22px;
        font-weight: 750;
        margin-bottom: 15px;
    }

    .metric-card {
        background: #0B1F38;
        border: 1px solid #164568;
        border-radius: 15px;
        padding: 20px;
        min-height: 125px;
        height: 100%;
    }

    .metric-label {
        color: #A8BED4;
        font-size: 14px;
    }

    .metric-value {
        color: #00D9FF;
        font-size: 25px;
        font-weight: 800;
        margin-top: 12px;
        overflow-wrap: anywhere;
    }

    .info-card {
        background: #0B1F38;
        border: 1px solid #164568;
        border-radius: 15px;
        padding: 22px;
        min-height: 220px;
        height: 100%;
    }

    .info-card p {
        color: #C5D8EA;
        line-height: 1.7;
    }

    .parameter {
        background: #102A45;
        border: 1px solid #164568;
        padding: 12px;
        border-radius: 10px;
        text-align: center;
        color: #D7EFFF;
        font-size: 14px;
        margin-bottom: 10px;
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

    footer {
        visibility: hidden;
    }

    #MainMenu {
        visibility: hidden;
    }
    </style>
    """)

    # =====================================
    # SIDEBAR BRANDING
    # =====================================

    with st.sidebar:

        st.html("""
        <div style="text-align:center; padding:22px 5px;">
            <div style="font-size:65px;">💧</div>
            <h1 style="font-size:27px; margin:5px 0;">
                Aqua<span style="color:#00D9FF;">Predict</span>
            </h1>
            <p style="color:#A8BED4; font-size:13px;">
                AI Water Quality Prediction
            </p>
        </div>
        """)

        st.divider()

        st.markdown("### 🎓 University AI Project")
        st.write("Water Quality Prediction")
        st.caption("Machine Learning • KNN Classifier")

        st.divider()

        st.markdown("### ⚙️ Project Information")
        st.caption("Algorithm: K-Nearest Neighbors")
        st.caption("Dataset: Kaggle Water Potability")
        st.caption("Input Features: 9")

        st.divider()

        if MODEL_PATH.exists():
            st.success("Trained Model Available")
        else:
            st.warning("Model File Not Found")

        st.html("""
        <div style="text-align:center; color:#7893AA;
                    font-size:12px; padding:10px;">
            AQUAPREDICT<br>
            Machine Learning Project
        </div>
        """)

    # =====================================
    # MAIN HEADER
    # =====================================

    st.html("""
    <div class="main-heading">
        Welcome to <span class="gradient-text">AquaPredict</span>
    </div>
    <div class="subtitle">
        AI-Powered Water Quality Prediction System
    </div>
    """)

    # =====================================
    # HERO SECTION
    # =====================================

    st.html("""
    <div class="hero">
        <div class="status">AI POWERED APPLICATION</div>
        <h1>💧 Predicting Water Potability</h1>
        <h2>Using Machine Learning</h2>
        <p>
            Analyze important water quality parameters and use
            a trained machine learning model to predict whether
            water is potable or not potable.
        </p>
        <p>
            <b>ML Algorithm:</b> K-Nearest Neighbors (KNN)
            &nbsp; | &nbsp;
            <b>Input Parameters:</b> 9
        </p>
    </div>
    """)

    # =====================================
    # PROJECT OVERVIEW - DYNAMIC METRICS
    # =====================================

    st.markdown(
        '<div class="section-title">📊 Project Overview</div>',
        unsafe_allow_html=True
    )

    total_records = len(df) if df is not None else 0

    accuracy = (
        metrics_data.get("accuracy")
        if metrics_data else None
    )

    dataset_value = (
        f"{total_records:,}"
        if df is not None else "Not Loaded"
    )

    accuracy_value = (
        f"{accuracy * 100:.2f}%"
        if accuracy is not None else "Not Evaluated"
    )

    overview_metrics = [
        ("📁 Dataset Records", dataset_value),
        ("🧪 Water Parameters", "09"),
        ("🤖 ML Algorithm", "KNN"),
        ("🎯 Model Accuracy", accuracy_value),
    ]

    cols = st.columns(4)

    for col, (label, value) in zip(cols, overview_metrics):

        with col:

            st.html(f"""
            <div class="metric-card">
                <div class="metric-label">{label}</div>
                <div class="metric-value">{value}</div>
            </div>
            """)

    st.write("")

    # =====================================
    # DATASET AND WORKFLOW
    # =====================================

    left, right = st.columns(2)

    with left:

        if df is not None:

            potable_count = int(
                (df["Potability"] == 1).sum()
            )

            not_potable_count = int(
                (df["Potability"] == 0).sum()
            )

            dataset_details = f"""
            <p><b>Dataset:</b> Kaggle Water Potability</p>
            <p><b>Total Records:</b> {len(df):,}</p>
            <p><b>Input Features:</b> 9</p>
            <p><b>Target Variable:</b> Potability</p>
            <p><b>Potable Samples:</b> {potable_count:,}</p>
            <p><b>Not Potable Samples:</b> {not_potable_count:,}</p>
            """

        else:

            dataset_details = """
            <p>Dataset file could not be loaded.</p>
            <p>Please check dataset/water_potability.csv.</p>
            """

        st.html(f"""
        <div class="info-card">
            <div class="section-title">🧬 Dataset Information</div>
            {dataset_details}
        </div>
        """)

    with right:

        st.html("""
        <div class="info-card">
            <div class="section-title">⚙️ Machine Learning Workflow</div>
            <p>01 &nbsp; Dataset Collection &amp; Exploration</p>
            <p>02 &nbsp; Data Preprocessing</p>
            <p>03 &nbsp; KNN Model Training</p>
            <p>04 &nbsp; Model Evaluation</p>
            <p>05 &nbsp; Water Quality Prediction</p>
        </div>
        """)

    st.write("")

    # =====================================
    # MODEL PERFORMANCE SUMMARY
    # =====================================

    st.markdown(
        '<div class="section-title">🎯 Model Performance Summary</div>',
        unsafe_allow_html=True
    )

    if metrics_data:

        metric_cols = st.columns(4)

        performance_items = [
            ("Accuracy", metrics_data.get("accuracy")),
            ("Precision", metrics_data.get("precision")),
            ("Recall", metrics_data.get("recall")),
            ("F1-Score", metrics_data.get("f1_score"))
        ]

        for col, (name, value) in zip(
            metric_cols, performance_items
        ):

            with col:

                display_value = (
                    f"{value * 100:.2f}%"
                    if value is not None else "N/A"
                )

                st.metric(name, display_value)

        cv_score = metrics_data.get(
            "cross_validation_macro_f1"
        )

        if cv_score is not None:
            st.caption(
                f"Cross-validation Macro F1-Score: "
                f"{cv_score * 100:.2f}%"
            )

    else:

        st.info(
            "Model metrics are not available. "
            "Please check results/metrics.json."
        )

    # =====================================
    # WATER QUALITY PARAMETERS
    # =====================================

    st.html("""
    <div class="section-title">🧪 Water Quality Parameters</div>
    <p style="color:#A8BED4;">
        The machine learning model uses the following
        nine parameters for water potability prediction.
    </p>
    """)

    parameters = [
        "pH",
        "Hardness",
        "Solids",
        "Chloramines",
        "Sulfate",
        "Conductivity",
        "Organic Carbon",
        "Trihalomethanes",
        "Turbidity",
    ]

    parameter_cols = st.columns(3)

    for i, parameter in enumerate(parameters):

        with parameter_cols[i % 3]:

            st.html(
                f'<div class="parameter">💧 {parameter}</div>'
            )

    # =====================================
    # FOOTER
    # =====================================

    st.write("")
    st.divider()

    st.html("""
    <div style="text-align:center; color:#7893AA;
                font-size:13px; padding:12px;">
        <b style="color:#00D9FF;">AquaPredict</b><br>
        Water Quality Prediction Using Machine Learning<br>
        <span style="font-size:11px;">
            Academic Machine Learning Project
        </span>
    </div>
    """)


# =========================================
# APPLICATION NAVIGATION
# =========================================

pages = [
    st.Page(
        dashboard,
        title="Dashboard",
        icon="💧",
        default=True,
    ),
    st.Page(
        "pages/2_Prediction.py",
        title="Prediction",
        icon="🧪",
    ),
    st.Page(
        "pages/3_Dataset_Analysis.py",
        title="Dataset Analysis",
        icon="📊",
    ),
    st.Page(
        "pages/4_Model_Performance.py",
        title="Model Performance",
        icon="🎯",
    ),
    st.Page(
        "pages/5_Visualizations.py",
        title="Visualizations",
        icon="📈",
    ),
    st.Page(
        "pages/6_About_Project.py",
        title="About Project",
        icon="ℹ️",
    ),
]

navigation = st.navigation(pages, position="sidebar")
navigation.run()
