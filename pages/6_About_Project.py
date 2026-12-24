
import streamlit as st

# =========================================
# PAGE CONFIGURATION
# =========================================

st.set_page_config(
    page_title="About Project | AquaPredict",
    page_icon="ℹ️",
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
    padding: 23px;
    min-height: 170px;
}

.info-card h3 {
    color: #00D9FF;
    font-size: 19px;
}

.info-card p {
    color: #C5D8EA;
    line-height: 1.8;
}

.parameter {
    background: #102A45;
    border: 1px solid #164568;
    border-radius: 10px;
    padding: 13px;
    text-align: center;
    color: #D7EFFF;
    margin-bottom: 10px;
}

.tech-card {
    background: #0B1F38;
    border: 1px solid #164568;
    border-radius: 12px;
    padding: 18px;
    text-align: center;
    min-height: 105px;
}

.tech-name {
    color: #00D9FF;
    font-size: 17px;
    font-weight: 700;
}

.tech-description {
    color: #A8BED4;
    font-size: 12px;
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
</style>
""")

# =========================================
# HEADER
# =========================================

st.markdown("""
<div class="page-title">
    About <span class="gradient-text">AquaPredict</span>
</div>

<div class="subtitle">
    Learn about our AI-powered water quality prediction project.
</div>
""", unsafe_allow_html=True)

# =========================================
# PROJECT INTRODUCTION
# =========================================

st.html("""
<div class="info-card">
    <span class="status">UNIVERSITY AI PROJECT</span>

    <h3>💧 AquaPredict — Water Quality Prediction</h3>

    <p>
        AquaPredict is a machine learning-based application
        designed to predict water potability using nine
        important water-quality parameters.
    </p>

    <p>
        The project uses the K-Nearest Neighbors (KNN)
        classification algorithm to classify water samples
        as Potable or Not Potable.
    </p>
</div>
""")

# =========================================
# PROBLEM STATEMENT
# =========================================

st.markdown(
    '<div class="section-title">🎯 Problem Statement</div>',
    unsafe_allow_html=True
)

st.html("""
<div class="info-card">
    <h3>Why Water Quality Prediction Matters</h3>

    <p>
        Water quality assessment is important for understanding
        whether water is suitable for drinking.
        Traditional testing may require laboratory facilities
        and specialized equipment.
    </p>

    <p>
        AquaPredict aims to demonstrate how machine learning
        can analyze water-quality measurements and provide
        an automated potability classification.
    </p>
</div>
""")

# =========================================
# PROJECT OBJECTIVES
# =========================================

st.markdown(
    '<div class="section-title">🚀 Project Objectives</div>',
    unsafe_allow_html=True
)

objectives = [
    ("01", "Dataset Analysis",
     "Explore and understand water-quality data."),
    ("02", "Data Preprocessing",
     "Prepare data for machine learning."),
    ("03", "KNN Model Training",
     "Develop a water potability classification model."),
    ("04", "Model Evaluation",
     "Evaluate the model using standard performance metrics."),
    ("05", "Prediction Dashboard",
     "Build an interactive Streamlit application.")
]

for number, title, description in objectives:
    st.html(f"""
    <div class="info-card"
         style="min-height:100px; margin-bottom:12px;
                display:flex; align-items:center; gap:20px;">

        <div style="font-size:27px; font-weight:800;
                    color:#00D9FF;">
            {number}
        </div>

        <div>
            <h3 style="margin:0 0 5px 0;">{title}</h3>
            <p style="margin:0;">{description}</p>
        </div>
    </div>
    """)

# =========================================
# MACHINE LEARNING ALGORITHM
# =========================================

st.markdown(
    '<div class="section-title">🤖 Machine Learning Algorithm</div>',
    unsafe_allow_html=True
)

st.html("""
<div class="info-card">
    <h3> K-Nearest Neighbors (KNN)</h3>

    <p>
        KNN is a supervised machine learning algorithm
        used for classification and regression tasks.
    </p>

    <p>
        It classifies a new data sample by examining the
        nearest training samples and determining the
        most common class among its selected neighbors.
    </p>

    <p>
        <b>Project Application:</b>
        Binary classification of water samples.
    </p>
</div>
""")

# =========================================
# WATER QUALITY PARAMETERS
# =========================================

st.markdown(
    '<div class="section-title">🧪 Nine Input Parameters</div>',
    unsafe_allow_html=True
)

parameters = [
    "pH",
    "Hardness",
    "Solids",
    "Chloramines",
    "Sulfate",
    "Conductivity",
    "Organic Carbon",
    "Trihalomethanes",
    "Turbidity"
]

cols = st.columns(3)

for i, parameter in enumerate(parameters):
    with cols[i % 3]:
        st.markdown(
            f'<div class="parameter">💧 {parameter}</div>',
            unsafe_allow_html=True
        )

# =========================================
# TECHNOLOGY STACK
# =========================================

st.markdown(
    '<div class="section-title">💻 Technology Stack</div>',
    unsafe_allow_html=True
)

technologies = [
    ("Python", "Programming Language"),
    ("Streamlit", "Dashboard Framework"),
    ("Pandas", "Data Analysis"),
    ("NumPy", "Numerical Computing"),
    ("Scikit-learn", "Machine Learning"),
    ("Matplotlib", "Data Visualization"),
    ("Joblib", "Model Serialization"),
    ("GitHub", "Version Control")
]

cols = st.columns(4)

for i, (name, description) in enumerate(technologies):
    with cols[i % 4]:
        st.html(f"""
        <div class="tech-card">
            <div class="tech-name">{name}</div>
            <div class="tech-description">{description}</div>
        </div>
        """)

# =========================================
# PROJECT WORKFLOW
# =========================================

st.markdown(
    '<div class="section-title">⚙️ Project Workflow</div>',
    unsafe_allow_html=True
)

workflow = [
    "Dataset Collection",
    "Exploratory Data Analysis",
    "Data Preprocessing",
    "KNN Model Training",
    "Model Evaluation",
    "Streamlit Dashboard",
    "Final Prediction"
]

for i, item in enumerate(workflow, 1):
    st.markdown(
        f'<div class="parameter">{i:02d} &nbsp; → &nbsp; {item}</div>',
        unsafe_allow_html=True
    )

# =========================================
# EXPECTED OUTCOMES
# =========================================

st.markdown(
    '<div class="section-title">🌟 Expected Outcomes</div>',
    unsafe_allow_html=True
)

st.html("""
<div class="info-card">
    <h3>Project Deliverables</h3>

    <p>✔ Interactive water-quality dashboard</p>
    <p>✔ Nine-parameter prediction interface</p>
    <p>✔ Dataset analysis and visualizations</p>
    <p>✔ KNN model performance evaluation</p>
    <p>✔ Automated water potability classification</p>
</div>
""")

# =========================================
# FOOTER
# =========================================

st.divider()

st.markdown("""
<p style="text-align:center;color:#7893AA;font-size:13px;">
    <b style="color:#00D9FF;">AquaPredict</b><br>
    Water Quality Prediction Using Machine Learning<br>
    Academic AI Project
</p>
""", unsafe_allow_html=True)
