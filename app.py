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

# --- Custom CSS ---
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

    .stApp::before {
        content: '';
        position: fixed;
        top: 0; left: 0;
        width: 100%; height: 100%;
        background: rgba(5, 10, 25, 0.82);
        z-index: 0;
    }

    .block-container {
        position: relative;
        z-index: 1;
        padding-top: 2rem;
        max-width: 750px !important;
    }

    /* Fade in animation */
    @keyframes fadeInUp {
        from { opacity: 0; transform: translateY(24px);}
        to   { opacity: 1; transform: translateY(0);}
    }
    .fade-in {
        animation: fadeInUp 0.6s ease both;
    }
    .fade-in-2 { animation: fadeInUp 0.6s ease 0.15s both; }
    .fade-in-3 { animation: fadeInUp 0.6s ease 0.3s both; }
    .fade-in-4 { animation: fadeInUp 0.6s ease 0.45s both; }

    /* Header */
    .header-box {
        text-align: center;
        padding: 2.5rem 1rem 1.8rem 1rem;
    }
    .header-box h1 {
        font-size: 2.6rem;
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
    .accent { color: #63b3ed; }

    /* Glass card — inputs INSIDE */
    .glass-card {
        background: rgba(255,255,255,0.07);
        border: 1px solid rgba(255,255,255,0.13);
        border-radius: 18px;
        padding: 2rem 2rem 1.5rem 2rem;
        margin-bottom: 1.5rem;
        backdrop-filter: blur(16px);
        -webkit-backdrop-filter: blur(16px);
    }
    .card-title {
        color: #e2e8f0;
        font-size: 0.72rem;
        font-weight: 600;
        letter-spacing: 2px;
        text-transform: uppercase;
        margin-bottom: 1.4rem;
        padding-bottom: 0.8rem;
        border-bottom: 1px solid rgba(255,255,255,0.09);
    }

    /* Input labels */
    label, .stSlider label, .stNumberInput label, .stSelectbox label {
        color: #a0aec0 !important;
        font-size: 0.85rem !important;
        font-weight: 500 !important;
    }

    /* Selectbox */
    .stSelectbox > div > div {
        background: rgba(255,255,255,0.07) !important;
        border: 1px solid rgba(255,255,255,0.13) !important;
        color: #e2e8f0 !important;
        border-radius: 10px !important;
    }

    /* Number input */
    .stNumberInput > div > div > input {
        background: rgba(255,255,255,0.07) !important;
        border: 1px solid rgba(255,255,255,0.13) !important;
        color: #e2e8f0 !important;
        border-radius: 10px !important;
    }

    /* Slider value */
    .stSlider [data-testid="stTickBar"] { color: #a0aec0; }

    /* Predict button */
    .stButton > button {
        background: linear-gradient(135deg, #3182ce, #553c9a) !important;
        color: white !important;
        border: none !important;
        border-radius: 12px !important;
        padding: 0.8rem 2rem !important;
        font-size: 1rem !important;
        font-weight: 600 !important;
        width: 100% !important;
        letter-spacing: 0.3px;
        box-shadow: 0 4px 20px rgba(49,130,206,0.4);
        transition: all 0.2s ease;
    }
    .stButton > button:hover {
        box-shadow: 0 6px 25px rgba(49,130,206,0.65) !important;
        transform: translateY(-2px);
    }

    /* Result high */
    .result-high {
        background: rgba(39,174,96,0.13);
        border: 1px solid rgba(39,174,96,0.35);
        border-left: 4px solid #27ae60;
        border-radius: 12px;
        padding: 1.4rem 1.6rem;
        animation: fadeInUp 0.5s ease both;
    }
    .result-high h3 { color: #68d391; margin: 0 0 0.3rem 0; font-size: 1.15rem; }
    .result-high p  { color: #c6f6d5; margin: 0; font-size: 0.95rem; }

    /* Result low */
    .result-low {
        background: rgba(243,156,18,0.1);
        border: 1px solid rgba(243,156,18,0.3);
        border-left: 4px solid #f39c12;
        border-radius: 12px;
        padding: 1.4rem 1.6rem;
        animation: fadeInUp 0.5s ease both;
    }
    .result-low h3 { color: #fbd38d; margin: 0 0 0.3rem 0; font-size: 1.15rem; }
    .result-low p  { color: #fefcbf; margin: 0; font-size: 0.95rem; }

    /* Metric boxes */
    [data-testid="metric-container"] {
        background: rgba(255,255,255,0.06);
        border: 1px solid rgba(255,255,255,0.1);
        border-radius: 10px;
        padding: 0.7rem 0.8rem;
        text-align: center;
    }
    [data-testid="metric-container"] label {
        color: #718096 !important;
        font-size: 0.72rem !important;
    }
    [data-testid="metric-container"] [data-testid="metric-value"] {
        color: #e2e8f0 !important;
        font-size: 0.95rem !important;
    }

    /* Progress bar */
    .stProgress > div > div {
        background: linear-gradient(90deg, #3182ce, #63b3ed) !important;
        border-radius: 10px;
    }

    /* Confidence text */
    .conf-text {
        color: #a0aec0;
        font-size: 0.88rem;
        margin-bottom: 0.5rem;
    }
    .conf-text strong { color: #63b3ed; }

    /* Section mini label */
    .mini-label {
        color: #4a5568;
        font-size: 0.72rem;
        font-weight: 600;
        letter-spacing: 1.5px;
        text-transform: uppercase;
        margin-bottom: 0.6rem;
    }

    /* Footer */
    .footer {
        text-align: center;
        color: #2d3748;
        font-size: 0.76rem;
        margin-top: 1.5rem;
        padding-bottom: 2rem;
    }

    /* Hide streamlit branding */
    #MainMenu { visibility: hidden; }
    footer { visibility: hidden; }
    header { visibility: hidden; }
    </style>
""", unsafe_allow_html=True)

# --- Load Model ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
model = joblib.load(os.path.join(BASE_DIR, "model.pkl"))
with open(os.path.join(BASE_DIR, "model_columns.json")) as f:
    model_columns = json.load(f)

# --- Header ---
st.markdown("""
    <div class="header-box fade-in">
        <h1>App Install <span class="accent">Predictor</span></h1>
        <p>Will your Google Play Store app reach <strong style="color:#63b3ed">1,000,000+</strong> installs?<br>Enter your details and find out.</p>
    </div>
""", unsafe_allow_html=True)

# --- Input Card ---
st.markdown('<div class="glass-card fade-in-2"><div class="card-title">App Details</div>', unsafe_allow_html=True)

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
st.markdown('<div class="fade-in-3">', unsafe_allow_html=True)
predict_clicked = st.button("Predict Install Potential")
st.markdown('</div>', unsafe_allow_html=True)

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
    st.markdown('<div class="glass-card fade-in-4"><div class="card-title">Prediction Result</div>', unsafe_allow_html=True)

    if prediction == 1:
        st.markdown("""
            <div class="result-high">
                <h3>High Install Potential</h3>
                <p>This app is predicted to reach <strong>1,000,000+ installs</strong>.</p>
            </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
            <div class="result-low">
                <h3>Low Install Potential</h3>
                <p>This app is predicted to stay <strong>below 1,000,000 installs</strong>.</p>
            </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown(f'<div style="text-align:center; margin: 1.2rem 0 0.5rem 0;"><span style="font-size:3rem; font-weight:700; color:#63b3ed;">{probability*100:.1f}%</span><br><span style="color:#a0aec0; font-size:0.9rem;">chance of reaching 1,000,000+ installs</span></div>', unsafe_allow_html=True)
    st.progress(float(probability))

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown(f"""
        <p class="mini-label">Input Summary</p>
        <div style="display:flex; gap:0.8rem; flex-wrap:wrap; margin-top:0.5rem;">
        <div style="background:rgba(255,255,255,0.06); border:1px solid rgba(255,255,255,0.1); border-radius:10px; padding:0.8rem 1rem; flex:1; min-width:80px;">
            <div style="color:#718096; font-size:0.72rem;">Rating</div>
            <div style="color:#e2e8f0; font-size:1rem; font-weight:600;">{rating:.1f}</div>
        </div>
        <div style="background:rgba(255,255,255,0.06); border:1px solid rgba(255,255,255,0.1); border-radius:10px; padding:0.8rem 1rem; flex:1; min-width:80px;">
            <div style="color:#718096; font-size:0.72rem;">Reviews</div>
            <div style="color:#e2e8f0; font-size:1rem; font-weight:600;">{reviews:,}</div>
        </div>
        <div style="background:rgba(255,255,255,0.06); border:1px solid rgba(255,255,255,0.1); border-radius:10px; padding:0.8rem 1rem; flex:1; min-width:80px;">
            <div style="color:#718096; font-size:0.72rem;">Type</div>
            <div style="color:#e2e8f0; font-size:1rem; font-weight:600;">{app_type}</div>
        </div>
        <div style="background:rgba(255,255,255,0.06); border:1px solid rgba(255,255,255,0.1); border-radius:10px; padding:0.8rem 1rem; flex:2; min-width:120px;">
            <div style="color:#718096; font-size:0.72rem;">Category</div>
            <div style="color:#e2e8f0; font-size:1rem; font-weight:600;">{category.replace("_", " ").title()}</div>
        </div>
        <div style="background:rgba(255,255,255,0.06); border:1px solid rgba(255,255,255,0.1); border-radius:10px; padding:0.8rem 1rem; flex:1; min-width:100px;">
            <div style="color:#718096; font-size:0.72rem;">Content</div>
            <div style="color:#e2e8f0; font-size:1rem; font-weight:600;">{content_rating}</div>
        </div>
        </div>
    """, unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

# --- Footer ---
st.markdown("""
    <div class="footer">
        Tuned Random Forest &nbsp;|&nbsp; Google Play Store Dataset (Kaggle) &nbsp;|&nbsp; CAI2C08 MLDP AY2026/2027
    </div>
""", unsafe_allow_html=True)
