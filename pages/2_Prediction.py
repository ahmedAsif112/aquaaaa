
import streamlit as st
from model.predict import predict_potability


# =========================================
# SESSION STATE INITIALIZATION
# =========================================

if "form_version" not in st.session_state:
    st.session_state["form_version"] = 0


# =========================================
# PAGE TITLE AND STYLING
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
    max-width: 1400px;
}

.page-title {
    color: #FFFFFF;
    font-size: 34px;
    font-weight: 800;
}

.gradient-text {
    background: linear-gradient(90deg, #00D9FF, #2684FF);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.page-subtitle {
    color: #A8BED4;
    font-size: 16px;
    margin-bottom: 25px;
}

.prediction-card {
    background: linear-gradient(110deg, #0B2948, #0D3655);
    border: 1px solid #087EA4;
    border-radius: 16px;
    padding: 24px;
    margin-bottom: 25px;
}

.prediction-card h3 {
    color: #00D9FF;
}

.prediction-card p {
    color: #C5E9F8;
    line-height: 1.7;
}

.section-heading {
    color: #00D9FF;
    font-size: 21px;
    font-weight: 750;
    margin: 15px 0;
}

div.stButton > button,
div.stFormSubmitButton > button {
    background: linear-gradient(90deg, #00C8E8, #1677FF);
    color: #041426;
    border: none;
    border-radius: 10px;
    font-weight: 750;
    min-height: 43px;
}

div.stButton > button:hover,
div.stFormSubmitButton > button:hover {
    border: 1px solid #00D9FF;
    color: white;
}

[data-testid="stForm"] {
    background: #0B1F38;
    border: 1px solid #164568;
    border-radius: 16px;
    padding: 22px;
}

div[data-baseweb="input"] {
    background-color: #102A45;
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
    Water Quality <span class="gradient-text">Prediction</span>
</div>

<div class="page-subtitle">
    Enter the nine water-quality parameters to receive
    a prediction from the trained KNN machine learning model.
</div>
""", unsafe_allow_html=True)


# =========================================
# INTRODUCTION
# =========================================

st.html("""
<div class="prediction-card">
    <h3>💧 Water Potability Assessment</h3>

    <p>
        Provide the nine measured water-quality parameters.
        The trained K-Nearest Neighbors (KNN) model will
        classify the sample as Potable or Not Potable.
    </p>

    <p>
        <b>Algorithm:</b> K-Nearest Neighbors (KNN)
        &nbsp; | &nbsp;
        <b>Input Features:</b> 9
    </p>
</div>
""")


# =========================================
# INPUT PARAMETERS HEADING
# =========================================

st.markdown(
    '<div class="section-heading">'
    '🧪 Enter Water Quality Parameters</div>',
    unsafe_allow_html=True
)


# =========================================
# CLEAR ALL BUTTON
# =========================================

if st.button("🗑️ Clear All Fields", key="clear_all_button"):

    # Remove previous prediction
    st.session_state.pop("prediction_result", None)

    # Generate fresh widget keys
    st.session_state["form_version"] += 1

    # Rerun application with empty inputs
    st.rerun()


# =========================================
# PREDICTION FORM
# =========================================

version = st.session_state["form_version"]

with st.form(f"water_prediction_form_{version}"):

    st.markdown("#### Water Sample Measurements")

    col1, col2, col3 = st.columns(3)

    with col1:

        ph = st.number_input(
            "pH",
            min_value=0.0,
            max_value=14.0,
            value=None,
            step=0.1,
            format="%.2f",
            placeholder="Enter pH value",
            key=f"ph_{version}",
            help="Enter the measured pH of the water sample."
        )

        hardness = st.number_input(
            "Hardness",
            min_value=0.0,
            value=None,
            step=0.1,
            format="%.2f",
            placeholder="Enter hardness",
            key=f"hardness_{version}"
        )

        solids = st.number_input(
            "Solids",
            min_value=0.0,
            value=None,
            step=0.1,
            format="%.2f",
            placeholder="Enter solids",
            key=f"solids_{version}"
        )

    with col2:

        chloramines = st.number_input(
            "Chloramines",
            min_value=0.0,
            value=None,
            step=0.1,
            format="%.2f",
            placeholder="Enter chloramines",
            key=f"chloramines_{version}"
        )

        sulfate = st.number_input(
            "Sulfate",
            min_value=0.0,
            value=None,
            step=0.1,
            format="%.2f",
            placeholder="Enter sulfate",
            key=f"sulfate_{version}"
        )

        conductivity = st.number_input(
            "Conductivity",
            min_value=0.0,
            value=None,
            step=0.1,
            format="%.2f",
            placeholder="Enter conductivity",
            key=f"conductivity_{version}"
        )

    with col3:

        organic_carbon = st.number_input(
            "Organic Carbon",
            min_value=0.0,
            value=None,
            step=0.1,
            format="%.2f",
            placeholder="Enter organic carbon",
            key=f"organic_carbon_{version}"
        )

        trihalomethanes = st.number_input(
            "Trihalomethanes",
            min_value=0.0,
            value=None,
            step=0.1,
            format="%.2f",
            placeholder="Enter trihalomethanes",
            key=f"trihalomethanes_{version}"
        )

        turbidity = st.number_input(
            "Turbidity",
            min_value=0.0,
            value=None,
            step=0.1,
            format="%.2f",
            placeholder="Enter turbidity",
            key=f"turbidity_{version}"
        )

    st.write("")

    submitted = st.form_submit_button(
        "🔍 Predict Water Quality",
        use_container_width=True
    )


# =========================================
# REAL KNN MODEL PREDICTION
# =========================================

if submitted:

    values = [
        ph,
        hardness,
        solids,
        chloramines,
        sulfate,
        conductivity,
        organic_carbon,
        trihalomethanes,
        turbidity
    ]

    if any(value is None for value in values):

        st.session_state.pop("prediction_result", None)

        st.warning(
            "Please enter all nine water-quality parameters."
        )

    else:

        try:

            # Call the trained KNN model
            result = predict_potability(values)

            # Store prediction for display
            st.session_state["prediction_result"] = result

            st.success(
                "Prediction generated successfully "
                "using the trained KNN model."
            )

        except FileNotFoundError as error:

            st.session_state.pop("prediction_result", None)
            st.error(f"Model file error: {error}")

        except ValueError as error:

            st.session_state.pop("prediction_result", None)
            st.error(f"Invalid input: {error}")

        except Exception as error:

            st.session_state.pop("prediction_result", None)
            st.error(f"Prediction failed: {error}")


# =========================================
# DISPLAY PREDICTION RESULT
# =========================================

st.write("")

st.markdown(
    '<div class="section-heading">'
    '📊 Prediction Result</div>',
    unsafe_allow_html=True
)

if "prediction_result" in st.session_state:

    result = st.session_state["prediction_result"]

    if result["prediction"] == 1:

        st.success("💧 Model Prediction: POTABLE")

        st.html("""
        <div class="prediction-card">
            <h3>✅ Potable Classification</h3>

            <p>
                The KNN model classified this water sample
                as Potable (Class 1).
            </p>
        </div>
        """)

    else:

        st.error("⚠️ Model Prediction: NOT POTABLE")

        st.html("""
        <div class="prediction-card">
            <h3>⚠️ Not Potable Classification</h3>

            <p>
                The KNN model classified this water sample
                as Not Potable (Class 0).
            </p>
        </div>
        """)

    st.caption(
        "Prediction generated using the trained "
        "K-Nearest Neighbors classification pipeline."
    )

else:

    st.info(
        "Enter all nine water-quality measurements "
        "and click Predict Water Quality to generate "
        "a prediction."
    )


# =========================================
# SAFETY DISCLAIMER
# =========================================

st.warning(
    "Educational use only: This machine-learning prediction "
    "does not certify drinking-water safety. Laboratory testing "
    "and applicable drinking-water standards are required."
)


# =========================================
# FOOTER
# =========================================

st.divider()

st.markdown("""
<p style="text-align:center; color:#7893AA; font-size:13px;">
    AquaPredict | Water Quality Prediction Using Machine Learning
</p>
""", unsafe_allow_html=True)
