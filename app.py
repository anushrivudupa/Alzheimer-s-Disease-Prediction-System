import streamlit as st
import numpy as np
import pickle
import streamlit.components.v1 as components
import base64
import sys
import sklearn

print("="*60)
print("PYTHON:", sys.executable)
print("SKLEARN:", sklearn.__version__)
print("="*60)

# ----------------------------
# LOAD MODELS AND ENCODER
# ----------------------------
print("Loading model_binary.pkl")
with open("model_binary.pkl", "rb") as f:
    model_binary = pickle.load(f)
print("Loaded model_binary.pkl")
print("Loading model_multi.pkl")
with open("model_multi.pkl", "rb") as f:
    model_multi = pickle.load(f)
print("Loaded model_multi.pkl")
print("Loading label_encoder.pkl")
with open("label_encoder.pkl", "rb") as f:
    label_encoder = pickle.load(f)
print("Loaded label_encoder.pkl")

# ----------------------------
# PAGE CONFIG
# ----------------------------
st.set_page_config(
    page_title="Alzheimer’s Disease Prediction",
    layout="centered",
    initial_sidebar_state="expanded"
)

# ----------------------------
# BACKGROUND IMAGE + STYLING

# ----------------------------
def add_bg(image_file):
    with open(image_file, "rb") as f:
        encoded = base64.b64encode(f.read()).decode()
    st.markdown(
    f"""
    <style>
    /* -------------------------------
       🔹 Background
    --------------------------------*/
    [data-testid="stAppViewContainer"] {{
        background-image: url("data:image/jpg;base64,{encoded}");
        background-size: cover;
        background-position: center;
        background-repeat: no-repeat;
    }}
    [data-testid="stHeader"], [data-testid="stToolbar"] {{
        background: rgba(0,0,0,0);
    }}

    /* -------------------------------
       🔹 Main Content Box
    --------------------------------*/
    div.main-box {{
        background: rgba(255, 255, 255, 0.78);
        backdrop-filter: blur(12px);
        border-radius: 20px;
        padding: 2rem 3rem;
        margin: 2rem auto;
        max-width: 950px;
        box-shadow: 0 6px 40px rgba(0,0,0,0.25);
        border: 1px solid rgba(255,255,255,0.4);
    }}

    /* -------------------------------
       🔹 Typography
    --------------------------------*/
    h1, h2, h3, h4, h5 {{
        color: #012a4a !important; /* Deep navy */
        font-family: 'Poppins', sans-serif;
        text-shadow: 0px 1px 3px rgba(255,255,255,0.6);
    }}
    h1 {{
        text-align: center;
        font-weight: 700;
    }}
    h2 {{
        margin-top: 1rem;
        font-weight: 600;
        color: #013a63 !important;
    }}
    h3 {{
        color: #014f86 !important;
        margin-bottom: 0.4rem;
    }}
    label, p, span, li {{
        color: #023e8a !important; /* Muted blue text */
        font-family: 'Poppins', sans-serif;
        font-weight: 500;
    }}

    /* -------------------------------
       🔹 Input Fields
    --------------------------------*/
    .stNumberInput input, 
    .stSelectbox div[data-baseweb="select"], 
    .stTextInput input {{
        background-color: rgba(255, 255, 255, 0.95) !important;
        border-radius: 10px !important;
        border: 1px solid rgba(0, 59, 102, 0.3) !important;
        color: #011627 !important; /* Dark navy text */
        font-size: 0.95rem;
    }}
    .stSlider {{
        background: rgba(255,255,255,0.7);
        border-radius: 10px;
    }}

    /* -------------------------------
       🔹 Buttons
    --------------------------------*/
    button[kind="primary"], .stButton>button {{
        background: linear-gradient(90deg, #014f86, #2a6f97, #468faf);
        color: #ffffff !important;
        border: none;
        border-radius: 10px;
        padding: 0.6rem 1.2rem;
        font-size: 1rem;
        transition: all 0.25s ease;
        box-shadow: 0 3px 10px rgba(0,0,0,0.25);
    }}
    .stButton>button:hover {{
        transform: scale(1.04);
        background: linear-gradient(90deg, #013a63, #1b4965, #1e6091);
    }}

    /* -------------------------------
       🔹 Result Section
    --------------------------------*/
    .result-box {{
        background: rgba(255, 255, 255, 0.88);
        border-radius: 10px;
        padding: 1rem 1.2rem;
        margin-top: 1rem;
        border: 1px solid rgba(1, 42, 74, 0.2);
        color: #012a4a !important;
    }}

    /* -------------------------------
       🔹 Sidebar
    --------------------------------*/
    [data-testid="stSidebar"] {{
        background: rgba(255, 255, 255, 0.65);
        backdrop-filter: blur(10px);
        color: #012a4a;
    }}
    [data-testid="stSidebar"] h1, [data-testid="stSidebar"] label, [data-testid="stSidebar"] p {{
        color: #013a63 !important;
    }}

    /* -------------------------------
       🔹 Radio Buttons & Links
    --------------------------------*/
    .stRadio label, .stMarkdown a {{
        color: #01497c !important;
    }}
    .stMarkdown a:hover {{
        text-decoration: underline;
        color: #012a4a !important;
    }}
    </style>
    """,
    unsafe_allow_html=True
)


add_bg("alzheimers_banner.jpg")

# ----------------------------
# SIDEBAR NAVIGATION
# ----------------------------
st.sidebar.title("Navigation")
page = st.sidebar.radio("Go to:", ["Introduction", "Input Form & Results", "AI Chatbot"])

# ----------------------------
# SESSION STATE INIT
# ----------------------------
if "user_inputs" not in st.session_state:
    st.session_state.user_inputs = {}

# ----------------------------
# PAGE 1: INTRODUCTION
# ----------------------------
if page == "Introduction":
    st.markdown(
        """
        <div class="main-box">
            <h1>Alzheimer’s Disease Prediction System</h1>
            <p style='font-size:1.1rem; text-align:justify;'>
            This intelligent system leverages <b>AI-driven models</b> to analyze clinical and cognitive indicators 
            for the early detection and staging of <b>Alzheimer’s Disease</b>.
            </p>
            <h3>Model Capabilities</h3>
            <ul>
                <li><b>Binary Classification:</b> Detects whether dementia is present or not.</li>
                <li><b>Multi-Class Classification:</b> Identifies the disease stage – Non Demented, Very Mild, Mild, or Moderate.</li>
            </ul>
            <p>
            The system evaluates <b>31 parameters</b> including demographics, lifestyle habits, medical history, 
            and cognitive assessments for accurate prediction.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

# ----------------------------
# PAGE 2: INPUT FORM + RESULTS
# ----------------------------
elif page == "Input Form & Results":
    st.markdown("<div class='main-box'>", unsafe_allow_html=True)
    st.header("Enter Clinical Parameters")

    # Split form into categories
    st.subheader("👤 Personal Information")
    age = st.number_input("Age (years)", 40, 100, st.session_state.user_inputs.get("Age", 65))
    gender = st.selectbox("Gender", ["Male", "Female"], index=0 if st.session_state.user_inputs.get("Gender", 1) == 1 else 1)
    ethnicity = st.number_input("Ethnicity (numeric code)", 0, 5, st.session_state.user_inputs.get("Ethnicity", 1))
    education = st.number_input("Education Level (years)", 0, 20, st.session_state.user_inputs.get("EducationLevel", 15))
    bmi = st.number_input("BMI", 10.0, 50.0, st.session_state.user_inputs.get("BMI", 23.5))

    st.subheader("🏃 Lifestyle Factors")
    smoking = st.selectbox("Smoking", ["No", "Yes"], index=st.session_state.user_inputs.get("Smoking", 0))
    alcohol = st.selectbox("Alcohol Consumption", ["No", "Yes"], index=st.session_state.user_inputs.get("AlcoholConsumption", 0))
    physical_activity = st.slider("Physical Activity (1-5)", 1, 5, st.session_state.user_inputs.get("PhysicalActivity", 3))
    diet_quality = st.slider("Diet Quality (1-5)", 1, 5, st.session_state.user_inputs.get("DietQuality", 3))
    sleep_quality = st.slider("Sleep Quality (1-5)", 1, 5, st.session_state.user_inputs.get("SleepQuality", 3))

    st.subheader("🩺 Medical History")
    family_history = st.selectbox("Family History of Alzheimer's", ["No", "Yes"], index=st.session_state.user_inputs.get("FamilyHistoryAlzheimers", 1))
    cardiovascular = st.selectbox("Cardiovascular Disease", ["No", "Yes"], index=st.session_state.user_inputs.get("CardiovascularDisease", 0))
    diabetes = st.selectbox("Diabetes", ["No", "Yes"], index=st.session_state.user_inputs.get("Diabetes", 0))
    depression = st.selectbox("Depression", ["No", "Yes"], index=st.session_state.user_inputs.get("Depression", 0))
    head_injury = st.selectbox("Head Injury", ["No", "Yes"], index=st.session_state.user_inputs.get("HeadInjury", 0))
    hypertension = st.selectbox("Hypertension", ["No", "Yes"], index=st.session_state.user_inputs.get("Hypertension", 1))

    st.subheader("🧬 Clinical Measurements")
    systolic = st.number_input("Systolic BP", 80, 200, st.session_state.user_inputs.get("SystolicBP", 120))
    diastolic = st.number_input("Diastolic BP", 50, 120, st.session_state.user_inputs.get("DiastolicBP", 80))
    chol_total = st.number_input("Cholesterol Total", 100, 300, st.session_state.user_inputs.get("CholesterolTotal", 180))
    chol_ldl = st.number_input("Cholesterol LDL", 50, 200, st.session_state.user_inputs.get("CholesterolLDL", 100))
    chol_hdl = st.number_input("Cholesterol HDL", 20, 100, st.session_state.user_inputs.get("CholesterolHDL", 50))
    chol_trig = st.number_input("Cholesterol Triglycerides", 50, 300, st.session_state.user_inputs.get("CholesterolTriglycerides", 150))

    st.subheader("🧩 Cognitive & Behavioral Assessments")
    mmse = st.number_input("MMSE Score (0-30)", 0, 30, st.session_state.user_inputs.get("MMSE", 25))
    functional = st.number_input("Functional Assessment (0-30)", 0, 30, st.session_state.user_inputs.get("FunctionalAssessment", 25))
    memory = st.slider("Memory Complaints (1-5)", 1, 5, st.session_state.user_inputs.get("MemoryComplaints", 2))
    behavioral = st.slider("Behavioral Problems (1-5)", 1, 5, st.session_state.user_inputs.get("BehavioralProblems", 1))
    adl = st.number_input("ADL (Activities of Daily Living)", 0, 30, st.session_state.user_inputs.get("ADL", 25))
    confusion = st.selectbox("Confusion", ["No", "Yes"], index=st.session_state.user_inputs.get("Confusion", 1))
    disorientation = st.selectbox("Disorientation", ["No", "Yes"], index=st.session_state.user_inputs.get("Disorientation", 1))
    personality = st.selectbox("Personality Changes", ["No", "Yes"], index=st.session_state.user_inputs.get("PersonalityChanges", 0))
    tasks = st.selectbox("Difficulty Completing Tasks", ["No", "Yes"], index=st.session_state.user_inputs.get("DifficultyCompletingTasks", 1))
    forgetfulness = st.selectbox("Forgetfulness", ["No", "Yes"], index=st.session_state.user_inputs.get("Forgetfulness", 1))

    # Save to session state
    st.session_state.user_inputs = {
        'Age': age, 'Gender': 1 if gender == "Male" else 0, 'Ethnicity': ethnicity,
        'EducationLevel': education, 'BMI': bmi, 'Smoking': 1 if smoking == "Yes" else 0,
        'AlcoholConsumption': 1 if alcohol == "Yes" else 0, 'PhysicalActivity': physical_activity,
        'DietQuality': diet_quality, 'SleepQuality': sleep_quality,
        'FamilyHistoryAlzheimers': 1 if family_history == "Yes" else 0,
        'CardiovascularDisease': 1 if cardiovascular == "Yes" else 0, 'Diabetes': 1 if diabetes == "Yes" else 0,
        'Depression': 1 if depression == "Yes" else 0, 'HeadInjury': 1 if head_injury == "Yes" else 0,
        'Hypertension': 1 if hypertension == "Yes" else 0, 'SystolicBP': systolic, 'DiastolicBP': diastolic,
        'CholesterolTotal': chol_total, 'CholesterolLDL': chol_ldl, 'CholesterolHDL': chol_hdl,
        'CholesterolTriglycerides': chol_trig, 'MMSE': mmse, 'FunctionalAssessment': functional,
        'MemoryComplaints': memory, 'BehavioralProblems': behavioral, 'ADL': adl,
        'Confusion': 1 if confusion == "Yes" else 0, 'Disorientation': 1 if disorientation == "Yes" else 0,
        'PersonalityChanges': 1 if personality == "Yes" else 0, 'DifficultyCompletingTasks': 1 if tasks == "Yes" else 0,
        'Forgetfulness': 1 if forgetfulness == "Yes" else 0, 'DoctorInCharge': 0
    }

    st.markdown("---")

    if st.button("Predict"):
        input_data = st.session_state.user_inputs
        X = np.array([input_data[f] for f in input_data.keys()]).reshape(1, -1)

        multi_pred_encoded = model_multi.predict(X)[0]
        multi_pred = label_encoder.inverse_transform([multi_pred_encoded])[0]
        
        if multi_pred == "Non Demented":
            st.session_state.binary_pred = 0
        else:
            st.session_state.binary_pred = 1

        st.session_state.multi_pred = multi_pred

    if st.session_state.get("binary_pred") is not None:
        st.subheader("Prediction Results")
        col1, col2 = st.columns(2)
        with col1:
            st.write("**Binary Classification:**")
            if st.session_state.binary_pred == 1:
                st.markdown("<div class='result-box'><h3 style='color:#c0392b;'>Dementia Detected</h3></div>", unsafe_allow_html=True)
            else:
                st.markdown("<div class='result-box'><h3 style='color:#27ae60;'>No Dementia Detected</h3></div>", unsafe_allow_html=True)
        with col2:
            st.write("**Multi-Class Classification:**")
            st.markdown(f"<div class='result-box'><h3 style='color:#2980b9;'>Stage: {st.session_state.multi_pred}</h3></div>", unsafe_allow_html=True)

    st.markdown("</div>", unsafe_allow_html=True)

# ----------------------------
# PAGE 3: CHATBOT PLACEHOLDER
# ----------------------------
elif page == "AI Chatbot":
    st.markdown("<div class='main-box'>", unsafe_allow_html=True)
    st.header("💬 AI Chatbot Assistant")
    st.write("Ask any questions related to Alzheimer’s, symptoms, diagnosis, or your prediction results.")

    chatbase_embed = """
    <iframe
    src="https://www.chatbase.co/chatbot-iframe/lVMN1D0oGSv7XyIo061lj"
    width="100%"
    style="height: 100%; min-height: 700px"
    frameborder="0"
></iframe>
    """
    components.html(chatbase_embed, height=700)
    st.markdown("</div>", unsafe_allow_html=True)
