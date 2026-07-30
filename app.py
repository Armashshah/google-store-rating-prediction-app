import joblib
import streamlit as st
import numpy as np
import pandas as pd
import json
import os

# --- Page Config ---
st.set_page_config(
    page_title="App Install Predictor",
    page_icon="🚀",
    layout="centered"
)

# --- Custom CSS with city night background ---
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');

    .stApp {
        background-image: url('https://images.unsplash.com/photo-1477959858617-67f85cf4f1df?w=1600&q=80');
        background-size: cover;
        background-position: center;
        background-attachment: fixed;
        font-family: 'Inter', sans-serif;
    }

    /* Dark overlay over background */
    .stApp::before {
        content: '';
        position: fixed;
        top: 0; left: 0;
        width: 100%; height: 100%;
        background: rgba(5, 10, 25, 0.82);
        z-index: 0;
    }

    /* All content above overlay */
    .block-container {
        position: relative;
        z-index: 1;
        padding-top: 2rem;
    }

    /* Header */
    .header-box {
        text-align: center;
        padding: 2.5rem 1rem 1.5rem 1rem;
        margin-bottom: 1.5rem;
    }
    .header-box h1 {
        font-size: 2.4rem;
        font-weight: 700;
        color: #ffffff;
        margin: 0;
        letter-spacing: -0.5px;
    }
    .header-box p {
        font-size: 1rem;
        color: #a0aec0;
        margin-top: 0.6rem;
    }
    .accent {
        color: #63b3ed;
    }

    /* Glass card */
    .glass-card {
        background: rgba(255, 255, 255, 0.06);
        border: 1px solid rgba(255, 255, 255, 0.12);
        border-radius: 16px;
        padding: 2rem;
        margin-bottom: 1.5rem;
        backdrop-filter: blur(12px);
    }
    .glass-card h3 {
        color: #e2e8f0;
        font-size: 1.1rem;
        font-weight: 600;
        margin-bottom: 1.2rem;
        border-bottom: 1px solid rgba(255,255,255,0.1);
        padding-bottom: 0.8rem;
    }

    /* Labels */
    .stSlider label, .stNumberInput label, .stSelectbox label {
        color: #cbd5e0 !important;
        font-size: 0.9rem !important;
    }

    /* Inputs */
    .stSelectbox > div > div {
        background: rgba(255,255,255,0.08) !important;
        border: 1px solid rgba(255,255,255,0.15) !important;
        color: white !important;
        border-radius: 10px !important;
    }
    .stNumberInput > div > div > input {
        background: rgba(255,255,255,0.08) !important;
        border: 1px solid rgba(255,255,255,0.15) !important;
        color: white !important;
        border-radius: 10px !important;
    }

    /* Predict button */
    .stButton > button {
        background: linear-gradient(135deg, #3182ce, #2b6cb0);
        color: white !important;
        border: none !important;
        border-radius: 10px !important;
        padding: 0.75rem 2rem !important;
        font-size: 1rem !important;
        font-weight: 600 !important;
        width: 100% !important;
        letter-spacing: 0.3px;
        transition: all 0.2s ease;
        box-shadow: 0 4px 15px rgba(49, 130, 206, 0.4);
    }
    .stButton > button:hover {
        background: linear-gradient(135deg, #2b6cb0, #2c5282) !important;
        box-shadow: 0 6px 20px rgba(49, 130, 206, 0.6) !important;
        transform: translateY(-1px);
    }

    /* Result high */
    .result-high {
        background: rgba(39, 174, 96, 0.15);
        border: 1px solid rgba(39, 174, 96, 0.4);
        border-left: 4px solid #27ae60;
        border-radius: 12px;
        padding: 1.5rem;
        margin-top: 1rem;
    }
    .result-high h3 { color: #68d391; margin: 0 0 0.4rem 0; }
    .result-high p { color: #c6f6d5; margin: 0; }

    /* Result low */
    .result-low {
        background: rgba(243, 156, 18, 0.12);
        border: 1px solid rgba(243, 156, 18, 0.35);
        border-left: 4px solid #f39c12;
        border-radius: 12px;
        padding: 1.5rem;
        margin-top: 1rem;
    }
    .result-low h3 { color: #fbd38d; margin: 0 0 0.4rem 0; }
    .result-low p { color: #fefcbf; margin: 0; }

    /* Metric boxes */
    [data-testid="metric-container"] {
        background: rgba(255,255,255,0.06);
        border: 1px solid rgba(255,255,255,0.1);
        border-radius: 10px;
        padding: 0.8rem;
    }
    [data-testid="metric-container"] label {
        color: #a0aec0 !important;
        font-size: 0.75rem !important;
    }
    [data-testid="metric-container"] [data-testid="metric-value"] {
        color: #e2e8f0 !important;
        font-size: 1rem !important;
    }

    /* Progress bar */
    .stProgress > div > div {
        background: linear-gradient(90deg, #3182ce, #63b3ed);
        border-radius: 10px;
    }

    /* Section label */
    .section-label {
        color: #63b3ed;
        font-size: 0.75rem;
        font-weight: 600;
        letter-spacing: 1.5px;
        text-transform: uppercase;
        margin-bottom: 0.3rem;
    }

    /* Footer */
    .footer {
        text-align: center;
        color: #4a5568;
        font-size: 0.78rem;
        margin-top: 2rem;
        padding-bottom: 2rem;
    }

    /* Hide streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
    </style>
""", unsafe_allow_html=True)

# --- Load Model ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
model = joblib.load(os.path.join(BASE_DIR, "model.pkl"))
with open(os.path.join(BASE_DIR, "model_columns.json")) as f:
    model_columns = json.load(f)

# --- Header ---
st.markdown("""
    <div class="header-box">
        <h1>App Install <span class="accent">Predictor</span></h1>
        <p>Will your Google Play Store app reach <strong style="color:#63b3ed">1,000,000+</strong> installs? Enter your details and find out.</p>
    </div>
""", unsafe_allow_html=True)

# --- Input Card ---
st.markdown('<div class="glass-card"><h3>App Details</h3>', unsafe_allow_html=True)

col1, col2 = st.columns(2)

with col1:
    rating = st.slider("App Rating", min_value=1.0, max_value=5.0, value=4.0, step=0.1)
    reviews = st.number_input("Number of Reviews", min_value=0, max_value=10000000, value=1000, step=100)
    app_type = st.selectbox("App Type", ["Free", "Paid"])

with col2:
    categories = [
        "ART_AND_DESIGN", "AUTO_AND_VEHICLES", "BEAUTY", "BOOKS_AND_REFERENCE",
        "BUSINESS", "COMICS", "COMMUNICATION", "DATING", "EDUCATION",
        "ENTERTAINMENT", "EVENTS", "FAMILY", "FINANCE", "FOOD_AND_DRINK",
        "GAME", "HEALTH_AND_FITNESS", "HOUSE_AND_HOME", "LIBRARIES_AND_DEMO",
        "LIFESTYLE", "MAPS_AND_NAVIGATION", "MEDICAL", "NEWS_AND_MAGAZINES",
        "PARENTING", "PERSONALIZATION", "PHOTOGRAPHY", "PRODUCTIVITY",
        "SHOPPING", "SOCIAL", "SPORTS", "TOOLS", "TRAVEL_AND_LOCAL",
        "VIDEO_PLAYERS", "WEATHER"
    ]
    category = st.selectbox("App Category", categories)
    content_rating = st.selectbox("Content Rating", [
        "Everyone", "Everyone 10+", "Teen", "Mature 17+", "Adults only 18+", "Unrated"
    ])

st.markdown('</div>', unsafe_allow_html=True)

# --- Predict Button ---
predict_clicked = st.button("Predict Install Potential")

if predict_clicked:

    # Input validation
    if reviews == 0 and rating < 2.0:
        st.error("Please enter realistic app details. An app with 0 reviews and a very low rating is unlikely to be a real submission.")
        st.stop()

    if reviews == 0:
        st.warning("You entered 0 reviews. Real apps usually have at least some reviews. The prediction may not reflect realistic scenarios.")

    # Build input DataFrame
    input_data = pd.DataFrame(columns=model_columns, data=[[0] * len(model_columns)])
    input_data = input_data.astype(float)

    input_data["Rating"] = rating
    input_data["Reviews"] = reviews
    input_data["Reviews_per_Rating"] = reviews / (rating + 1)

    if app_type == "Paid":
        if "Type_Paid" in model_columns:
            input_data["Type_Paid"] = 1

    cat_col = f"Category_{category}"
    if cat_col in model_columns:
        input_data[cat_col] = 1

    cr_col = f"Content Rating_{content_rating}"
    if cr_col in model_columns:
        input_data[cr_col] = 1

    df_input = input_data[model_columns]

    prediction = model.predict(df_input)[0]
    probability = model.predict_proba(df_input)[0][1]

    # --- Result Card ---
    st.markdown('<div class="glass-card"><h3>Prediction Result</h3>', unsafe_allow_html=True)

    if prediction == 1:
        st.markdown(f"""
            <div class="result-high">
                <h3>High Install Potential</h3>
                <p>This app is predicted to reach <strong>1,000,000+ installs</strong>.</p>
            </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
            <div class="result-low">
                <h3>Low Install Potential</h3>
                <p>This app is predicted to stay <strong>below 1,000,000 installs</strong>.</p>
            </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown(f'<p style="color:#a0aec0; font-size:0.9rem;">Confidence: <strong style="color:#63b3ed">{probability*100:.1f}%</strong> chance of reaching 1M+ installs</p>', unsafe_allow_html=True)
    st.progress(float(probability))

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<p class="section-label">Input Summary</p>', unsafe_allow_html=True)
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Rating", f"{rating:.1f}")
    c2.metric("Reviews", f"{reviews:,}")
    c3.metric("Type", app_type)
    c4.metric("Category", category.replace("_", " ").title()[:8])
    c5.metric("Content", content_rating[:6])

    st.markdown('</div>', unsafe_allow_html=True)

# --- Footer ---
st.markdown("""
    <div class="footer">
        Tuned Random Forest Classifier &nbsp;|&nbsp; Google Play Store Dataset (Kaggle) &nbsp;|&nbsp; CAI2C08 MLDP AY2026/2027
    </div>
""", unsafe_allow_html=True)
