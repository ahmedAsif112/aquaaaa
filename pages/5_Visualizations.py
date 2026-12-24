
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# =========================================
# PAGE CONFIGURATION
# =========================================

st.set_page_config(
    page_title="Visualizations | AquaPredict",
    page_icon="📈",
    layout="wide"
)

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
# DATASET LOADING
# =========================================

BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_PATH = BASE_DIR / "dataset" / "water_potability.csv"


@st.cache_data
def load_dataset():
    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATASET_PATH}"
        )

    return pd.read_csv(DATASET_PATH)


try:
    df = load_dataset()
except Exception as e:
    st.error(f"Unable to load dataset: {e}")
    st.stop()


FEATURES = [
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

DISPLAY_NAMES = {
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

required_columns = FEATURES + ["Potability"]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    st.error(
        f"Dataset is missing columns: {missing_columns}"
    )
    st.stop()

# =========================================
# MATPLOTLIB STYLE
# =========================================

sns.set_theme(style="darkgrid")

plt.rcParams.update({
    "figure.facecolor": "#0B1F38",
    "axes.facecolor": "#0B1F38",
    "axes.edgecolor": "#41617D",
    "axes.labelcolor": "#DCEAF7",
    "xtick.color": "#C5D8EA",
    "ytick.color": "#C5D8EA",
    "text.color": "#F1F5F9",
    "grid.color": "#29445F",
    "font.size": 10
})

# =========================================
# HEADER
# =========================================

st.markdown("""
<div class="page-title">
    Data <span class="gradient-text">Visualizations</span>
</div>

<div class="subtitle">
    Explore water-quality data through interactive charts
    and graphical representations.
</div>
""", unsafe_allow_html=True)

# =========================================
# INTRODUCTION
# =========================================

st.html("""
<div class="info-card">
    <span class="status">DATA VISUALIZATION MODULE</span>
    <h3>📈 Water Quality Analytics</h3>
    <p>
        Explore the Water Potability dataset using actual
        statistical charts, feature distributions and
        correlation analysis.
    </p>
</div>
""")

# =========================================
# DATASET SUMMARY
# =========================================

st.markdown(
    '<div class="section-title">📊 Dataset Overview</div>',
    unsafe_allow_html=True
)

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric("Total Records", f"{len(df):,}")

with col2:
    st.metric("Input Features", len(FEATURES))

with col3:
    st.metric("Potable Samples", int(
        (df["Potability"] == 1).sum()
    ))

with col4:
    st.metric("Not Potable", int(
        (df["Potability"] == 0).sum()
    ))

# =========================================
# CHART 1: POTABILITY DISTRIBUTION
# =========================================

st.markdown(
    '<div class="section-title">🎯 Potability Distribution</div>',
    unsafe_allow_html=True
)

class_counts = (
    df["Potability"]
    .map({0: "Not Potable", 1: "Potable"})
    .value_counts()
    .reindex(["Not Potable", "Potable"], fill_value=0)
)

fig, ax = plt.subplots(figsize=(9, 4))

bars = ax.bar(
    class_counts.index,
    class_counts.values,
    color=["#2684FF", "#00D9FF"],
    width=0.55
)

ax.set_title(
    "Water Potability Class Distribution",
    fontsize=14,
    fontweight="bold",
    color="white",
    pad=15
)

ax.set_xlabel("Water Class")
ax.set_ylabel("Number of Samples")

for bar in bars:
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height(),
        f"{int(bar.get_height()):,}",
        ha="center",
        va="bottom",
        color="white",
        fontweight="bold"
    )

st.pyplot(fig, use_container_width=True)
plt.close(fig)

# =========================================
# CHART 2: FEATURE DISTRIBUTIONS
# =========================================

st.markdown(
    '<div class="section-title">🧪 Water Parameter Distributions</div>',
    unsafe_allow_html=True
)

st.write(
    "The following histograms show the distribution "
    "of all nine water-quality parameters."
)

for start in range(0, len(FEATURES), 3):

    cols = st.columns(3)

    for col, feature in zip(
        cols,
        FEATURES[start:start + 3]
    ):
        with col:

            fig, ax = plt.subplots(figsize=(5, 3.5))

            sns.histplot(
                data=df,
                x=feature,
                bins=25,
                kde=True,
                color="#00D9FF",
                ax=ax
            )

            ax.set_title(
                DISPLAY_NAMES[feature],
                color="white",
                fontweight="bold"
            )

            ax.set_xlabel(DISPLAY_NAMES[feature])
            ax.set_ylabel("Frequency")

            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

# =========================================
# CHART 3: CORRELATION HEATMAP
# =========================================

st.markdown(
    '<div class="section-title">🔗 Feature Correlation Heatmap</div>',
    unsafe_allow_html=True
)

correlation = df[FEATURES + ["Potability"]].corr()

fig, ax = plt.subplots(figsize=(12, 8))

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    linewidths=0.5,
    ax=ax,
    annot_kws={"size": 8}
)

ax.set_title(
    "Correlation Between Water Quality Features",
    color="white",
    fontsize=14,
    fontweight="bold",
    pad=15
)

st.pyplot(fig, use_container_width=True)
plt.close(fig)

# =========================================
# CHART 4: FEATURE COMPARISON
# =========================================

st.markdown(
    '<div class="section-title">⚖️ Feature Comparison</div>',
    unsafe_allow_html=True
)

selected_feature = st.selectbox(
    "Select a water-quality parameter:",
    FEATURES,
    format_func=lambda x: DISPLAY_NAMES[x]
)

comparison_df = df[
    [selected_feature, "Potability"]
].dropna().copy()

comparison_df["Water Class"] = (
    comparison_df["Potability"]
    .map({0: "Not Potable", 1: "Potable"})
)

fig, ax = plt.subplots(figsize=(9, 4.5))

sns.boxplot(
    data=comparison_df,
    x="Water Class",
    y=selected_feature,
    hue="Water Class",
    palette={
        "Not Potable": "#2684FF",
        "Potable": "#00D9FF"
    },
    legend=False,
    ax=ax
)

ax.set_title(
    f"{DISPLAY_NAMES[selected_feature]} by Potability Class",
    color="white",
    fontweight="bold",
    pad=15
)

ax.set_xlabel("Water Class")
ax.set_ylabel(DISPLAY_NAMES[selected_feature])

st.pyplot(fig, use_container_width=True)
plt.close(fig)

# =========================================
# FEATURE STATISTICS
# =========================================

st.markdown(
    '<div class="section-title">📋 Feature Statistics</div>',
    unsafe_allow_html=True
)

statistics = df[FEATURES].describe().T

statistics.index = [
    DISPLAY_NAMES[x] for x in statistics.index
]

st.dataframe(
    statistics.round(2),
    use_container_width=True
)

# =========================================
# VISUALIZATION INFORMATION
# =========================================

st.markdown(
    '<div class="section-title">💡 Visualization Information</div>',
    unsafe_allow_html=True
)

left, right = st.columns(2)

with left:
    st.html("""
    <div class="info-card">
        <h3>📊 Statistical Charts</h3>
        <p>• Histograms</p>
        <p>• Distribution plots</p>
        <p>• Class distribution bar chart</p>
        <p>• Feature comparison boxplot</p>
    </div>
    """)

with right:
    st.html("""
    <div class="info-card">
        <h3>🔬 Analytical Charts</h3>
        <p>• Correlation heatmap</p>
        <p>• Feature relationships</p>
        <p>• Potability class comparison</p>
        <p>• Descriptive statistics</p>
    </div>
    """)

# =========================================
# FOOTER
# =========================================

st.divider()

st.markdown("""
<p style="text-align:center;color:#7893AA;font-size:13px;">
    AquaPredict | Data Visualization Module
</p>
""", unsafe_allow_html=True)
