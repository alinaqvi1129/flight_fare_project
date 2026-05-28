import streamlit as st
import pandas as pd
import numpy as np
import joblib
from datetime import datetime
import plotly.express as px
import plotly.graph_objects as go

# -----------------------------
# PAGE CONFIG
# -----------------------------
st.set_page_config(
    page_title="AI Flight Price Predictor",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# -----------------------------
# CUSTOM CSS
# -----------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=Outfit:wght@400;500;600;700;800&display=swap');

    /* Global Reset & Body Styling */
    html, body, [data-testid="stAppViewContainer"] {
        background-color: #080b11;
        background: radial-gradient(circle at 10% 20%, rgba(99, 102, 241, 0.12) 0%, rgba(8, 11, 17, 1) 90%);
        font-family: 'Inter', sans-serif;
        color: #e2e8f0;
    }

    /* Sidebar Custom Styling */
    [data-testid="stSidebar"] {
        background-color: rgba(13, 17, 28, 0.95) !important;
        border-right: 1px solid rgba(99, 102, 241, 0.15) !important;
        box-shadow: 10px 0 30px rgba(0, 0, 0, 0.5) !important;
    }
    
    [data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 {
        color: white !important;
        font-family: 'Outfit', sans-serif;
        background: linear-gradient(135deg, #ffffff 30%, #a5b4fc 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }

    /* Headings */
    h1, h2, h3, h4, h5, h6 {
        font-family: 'Outfit', sans-serif;
        font-weight: 700;
        letter-spacing: -0.02em;
        background: linear-gradient(135deg, #ffffff 30%, #a5b4fc 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }

    /* Streamlit Selectbox and Widgets styling */
    .stSelectbox div[data-baseweb="select"] {
        background: rgba(255, 255, 255, 0.03) !important;
        border: 1px solid rgba(255, 255, 255, 0.08) !important;
        border-radius: 12px !important;
        color: white !important;
        transition: all 0.3s ease !important;
    }
    .stSelectbox div[data-baseweb="select"]:hover {
        border-color: rgba(99, 102, 241, 0.4) !important;
        box-shadow: 0 0 10px rgba(99, 102, 241, 0.1) !important;
    }
    
    /* Styling Slider Tracks and Handles */
    .stSlider [data-baseweb="slider"] {
        padding: 15px 0 !important;
    }
    .stSlider [data-baseweb="slider"] > div {
        background-color: rgba(255, 255, 255, 0.05) !important;
        height: 6px !important;
    }
    .stSlider [data-baseweb="slider"] > div > div {
        background-color: #6366f1 !important;
    }
    .stSlider [data-baseweb="slider"] [role="slider"] {
        background-color: #ffffff !important;
        border: 2px solid #a855f7 !important;
        box-shadow: 0 0 10px rgba(168, 85, 247, 0.8) !important;
        width: 18px !important;
        height: 18px !important;
    }

    /* Predict Button Styling */
    div.stButton > button {
        background: linear-gradient(135deg, #6366f1 0%, #a855f7 100%) !important;
        color: white !important;
        border: none !important;
        border-radius: 14px !important;
        font-family: 'Outfit', sans-serif !important;
        font-weight: 700 !important;
        font-size: 1.1rem !important;
        height: 54px !important;
        box-shadow: 0 4px 20px rgba(99, 102, 241, 0.4) !important;
        transition: all 0.3s cubic-bezier(0.175, 0.885, 0.32, 1.275) !important;
        text-transform: uppercase !important;
        letter-spacing: 0.05em !important;
        cursor: pointer !important;
    }
    div.stButton > button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 8px 30px rgba(168, 85, 247, 0.6) !important;
        background: linear-gradient(135deg, #4f46e5 0%, #9333ea 100%) !important;
    }
    div.stButton > button:active {
        transform: translateY(1px) !important;
    }

    /* Glowing Ticket Container for Prediction */
    .ticket-container {
        background: radial-gradient(circle at 100% 50%, #080b11 15px, transparent 16px),
                    radial-gradient(circle at 0% 50%, #080b11 15px, transparent 16px),
                    linear-gradient(135deg, rgba(99, 102, 241, 0.15) 0%, rgba(168, 85, 247, 0.15) 100%);
        backdrop-filter: blur(20px);
        -webkit-backdrop-filter: blur(20px);
        border: 1.5px solid rgba(168, 85, 247, 0.3);
        border-radius: 24px;
        padding: 35px;
        position: relative;
        box-shadow: 0 0 30px rgba(168, 85, 247, 0.25), inset 0 0 15px rgba(255, 255, 255, 0.05);
        margin: 30px 0;
        overflow: hidden;
    }
    .ticket-container::before {
        content: '';
        position: absolute;
        top: -50%;
        left: -50%;
        width: 200%;
        height: 200%;
        background: radial-gradient(circle, rgba(255, 255, 255, 0.03) 0%, transparent 80%);
        pointer-events: none;
        animation: rotate-glow 20s linear infinite;
    }
    @keyframes rotate-glow {
        0% { transform: rotate(0deg); }
        100% { transform: rotate(360deg); }
    }

    .ticket-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        border-bottom: 1px dashed rgba(255, 255, 255, 0.15);
        padding-bottom: 20px;
        margin-bottom: 20px;
    }
    .ticket-title {
        font-family: 'Outfit', sans-serif;
        font-size: 14px;
        text-transform: uppercase;
        letter-spacing: 0.15em;
        color: #a5b4fc;
        font-weight: 600;
    }
    .ticket-barcode {
        font-size: 24px;
        color: rgba(255, 255, 255, 0.25);
        letter-spacing: 2px;
    }
    .ticket-price {
        font-family: 'Outfit', sans-serif;
        font-size: 48px;
        font-weight: 800;
        color: #ffffff;
        text-shadow: 0 0 20px rgba(255, 255, 255, 0.3), 0 0 40px rgba(168, 85, 247, 0.4);
        margin: 10px 0;
    }
    .ticket-detail {
        font-size: 11px;
        color: #94a3b8;
        text-transform: uppercase;
        letter-spacing: 0.1em;
    }

    /* Custom Metrics */
    .custom-metric {
        background: rgba(255, 255, 255, 0.02) !important;
        border: 1px solid rgba(255, 255, 255, 0.05) !important;
        border-radius: 16px !important;
        padding: 20px !important;
        text-align: center !important;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.2) !important;
        transition: all 0.3s ease !important;
    }
    .custom-metric:hover {
        border-color: rgba(99, 102, 241, 0.25) !important;
        transform: translateY(-2px) !important;
        background: rgba(255, 255, 255, 0.04) !important;
    }
    .custom-metric-value {
        font-family: 'Outfit', sans-serif !important;
        font-size: 22px !important;
        font-weight: 700 !important;
        margin-top: 5px !important;
    }
    .custom-metric-label {
        font-size: 11px !important;
        color: #64748b !important;
        text-transform: uppercase !important;
        letter-spacing: 0.1em !important;
        font-weight: 500 !important;
    }

    /* Glow Divider */
    .glow-divider {
        height: 1px;
        background: linear-gradient(to right, transparent, rgba(99, 102, 241, 0.3), rgba(168, 85, 247, 0.3), transparent);
        margin: 30px 0;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# -----------------------------
# TITLE
# -----------------------------
st.markdown(
    """
    <div style="text-align: center; padding: 20px 0 10px 0;">
        <h1 style="font-size: 3.2rem; font-weight: 800; margin-bottom: 10px; background: linear-gradient(135deg, #ffffff 0%, #6366f1 50%, #a855f7 100%); -webkit-background-clip: text; -webkit-text-fill-color: transparent;">
            ✈️ AI Flight Price Predictor
        </h1>
        <p style="font-size: 1.15rem; color: #94a3b8; font-weight: 400; max-width: 650px; margin: 0 auto 20px auto;">
            Harnessing machine learning algorithms to forecast airline ticket fares across major Indian metro cities with outstanding precision.
        </p>
        <div class="glow-divider" style="margin-top: 10px;"></div>
    </div>
    """,
    unsafe_allow_html=True
)

# -----------------------------
# LOAD MODEL
# -----------------------------
# Save your trained model using:
# joblib.dump(model, 'flight_model.pkl')

try:
    model = joblib.load("flight_model.pkl")
except:
    model = None

# -----------------------------
# SIDEBAR
# -----------------------------
st.sidebar.markdown(
    """
    <div style="font-family: 'Outfit', sans-serif; font-size: 14px; font-weight: 700; color: #a5b4fc; background: rgba(99, 102, 241, 0.08); padding: 10px 16px; border-radius: 12px; border: 1.5px solid rgba(99, 102, 241, 0.2); margin-bottom: 25px; text-align: center; box-shadow: 0 4px 12px rgba(0,0,0,0.15);">
        👤 Made by Ali Naqvi
    </div>
    """,
    unsafe_allow_html=True
)
st.sidebar.title("⚙️ Flight Details")

airline = st.sidebar.selectbox(
    "Airline",
    ["AirAsia", "Air India", "GO FIRST", "Indigo", "SpiceJet", "Vistara"]
)

source_city = st.sidebar.selectbox(
    "Source City",
    ["Delhi", "Mumbai", "Bangalore", "Kolkata", "Hyderabad", "Chennai"]
)

destination_city = st.sidebar.selectbox(
    "Destination City",
    ["Delhi", "Mumbai", "Bangalore", "Kolkata", "Hyderabad", "Chennai"]
)

flight_class = st.sidebar.selectbox(
    "Class",
    ["Economy", "Business"]
)

stops = st.sidebar.selectbox(
    "Stops",
    [0, 1, 2]
)

# -----------------------------
# TIME INPUTS
# -----------------------------
st.markdown("### 🕒 Travel Schedule & Duration")

col1, col2 = st.columns(2)

with col1:
    st.markdown("##### 🛫 Departure Settings")
    departure_hour = st.slider("Departure Hour (24h format)", 0, 23, 10, help="Select the scheduled departure hour.")
    duration = st.slider("Flight Duration (Hours)", 1.0, 24.0, 5.0, step=0.5, help="Select the total flight duration in hours.")

with col2:
    st.markdown("##### 🛬 Arrival & Booking Settings")
    arrival_hour = st.slider("Arrival Hour (24h format)", 0, 23, 15, help="Select the scheduled arrival hour.")
    days_left = st.slider("Days Remaining Before Departure", 1, 60, 10, help="Number of days remaining until the flight departure date.")

# -----------------------------
# TIME CATEGORIES
# -----------------------------
def get_time_category(hour):
    if 0 <= hour < 4:
        return "Late_Night"
    elif 4 <= hour < 8:
        return "Early_Morning"
    elif 8 <= hour < 12:
        return "Morning"
    elif 12 <= hour < 16:
        return "Afternoon"
    elif 16 <= hour < 20:
        return "Evening"
    else:
        return "Night"


departure_time = get_time_category(departure_hour)
arrival_time = get_time_category(arrival_hour)

# -----------------------------
# FEATURE ENGINEERING
# -----------------------------
# Initialize all features in the exact correct order the model expects
feature_cols = [
    'stops', 'duration', 'days_left',
    'airline_AirAsia', 'airline_Air India', 'airline_GO FIRST', 'airline_Indigo', 'airline_SpiceJet', 'airline_Vistara',
    'source_city_Bangalore', 'source_city_Chennai', 'source_city_Delhi', 'source_city_Hyderabad', 'source_city_Kolkata', 'source_city_Mumbai',
    'destination_city_Bangalore', 'destination_city_Chennai', 'destination_city_Delhi', 'destination_city_Hyderabad', 'destination_city_Kolkata', 'destination_city_Mumbai',
    'departure_time_Afternoon', 'departure_time_Early_Morning', 'departure_time_Evening', 'departure_time_Late_Night', 'departure_time_Morning', 'departure_time_Night',
    'arrival_time_Afternoon', 'arrival_time_Early_Morning', 'arrival_time_Evening', 'arrival_time_Morning', 'arrival_time_Night',
    'class_Business', 'class_Economy'
]

input_dict = {col: 0 for col in feature_cols}

# Set numerical values
input_dict['stops'] = stops
input_dict['duration'] = duration
input_dict['days_left'] = days_left

# Set active one-hot values
if f'airline_{airline}' in input_dict:
    input_dict[f'airline_{airline}'] = 1

if f'source_city_{source_city}' in input_dict:
    input_dict[f'source_city_{source_city}'] = 1

if f'destination_city_{destination_city}' in input_dict:
    input_dict[f'destination_city_{destination_city}'] = 1

if f'departure_time_{departure_time}' in input_dict:
    input_dict[f'departure_time_{departure_time}'] = 1

if f'arrival_time_{arrival_time}' in input_dict:
    input_dict[f'arrival_time_{arrival_time}'] = 1

if flight_class == 'Economy':
    input_dict['class_Economy'] = 1
elif flight_class == 'Business':
    input_dict['class_Business'] = 1

# Convert to DataFrame with the exact column order
input_df = pd.DataFrame([input_dict])[feature_cols]

# -----------------------------
# PREDICTION
# -----------------------------
if st.button("🔮 Predict Flight Price"):

    if model is not None:
        # Use .values to avoid feature names warnings in sklearn
        prediction = model.predict(input_df.values)[0]

        # Ensure prediction is non-negative
        prediction = max(0.0, prediction)

        # Ultra-Aesthetic Boarding Pass Ticket Design
        st.markdown(
            f"""
            <div class="ticket-container">
                <div class="ticket-header">
                    <span class="ticket-title">BOARDING PASS • AI PRICE FORECAST</span>
                    <span class="ticket-barcode">||||| | |||| || ||| |||| |</span>
                </div>
                <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 20px;">
                    <div>
                        <div class="ticket-detail">Flight Route</div>
                        <div style="font-size: 22px; font-weight: 700; color: white; margin-top: 5px; font-family: 'Outfit', sans-serif;">
                            {source_city} ➔ {destination_city}
                        </div>
                        <div style="font-size: 13px; color: #a5b4fc; margin-top: 5px; font-weight: 500;">
                            🛫 {airline} • {flight_class} Class • {stops} Stops
                        </div>
                    </div>
                    <div style="text-align: right; min-width: 150px;">
                        <div class="ticket-detail">Estimated Fare</div>
                        <div class="ticket-price">₹ {prediction:,.0f}</div>
                        <div style="font-size: 11px; color: #94a3b8; font-style: italic; margin-top: 2px;">
                            Booked {days_left} days prior to departure
                        </div>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

        # -----------------------------
        # PRICE CATEGORY & DETAILED ANALYSIS
        # -----------------------------
        st.markdown("### 📊 Fare Analysis & Overview")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.markdown(
                f"""
                <div class="custom-metric">
                    <div class="custom-metric-label">Seat Class</div>
                    <div class="custom-metric-value" style="color: #06b6d4;">✨ {flight_class}</div>
                </div>
                """,
                unsafe_allow_html=True
            )

        with col2:
            st.markdown(
                f"""
                <div class="custom-metric">
                    <div class="custom-metric-label">Layover Stops</div>
                    <div class="custom-metric-value" style="color: #6366f1;">📍 {stops} Stop(s)</div>
                </div>
                """,
                unsafe_allow_html=True
            )

        with col3:
            st.markdown(
                f"""
                <div class="custom-metric">
                    <div class="custom-metric-label">Booking Window</div>
                    <div class="custom-metric-value" style="color: #a855f7;">📅 {days_left} Days Left</div>
                </div>
                """,
                unsafe_allow_html=True
            )

        # -----------------------------
        # PRICE BAR (Gauge Chart Customization)
        # -----------------------------
        fig = go.Figure(go.Indicator(
            mode = "gauge+number",
            value = prediction,
            title = {'text': "Estimated Price Distribution", 'font': {'size': 18, 'family': 'Outfit', 'color': '#ffffff'}},
            number = {'font': {'size': 32, 'family': 'Outfit', 'color': '#ffffff'}, 'prefix': "₹ "},
            gauge = {
                'axis': {'range': [None, 60000], 'tickwidth': 1, 'tickcolor': "rgba(255,255,255,0.4)"},
                'bar': {'color': "#6366f1", 'thickness': 0.25},
                'bgcolor': "rgba(255,255,255,0.05)",
                'borderwidth': 1,
                'bordercolor': "rgba(255,255,255,0.1)",
                'steps': [
                    {'range': [0, 15000], 'color': 'rgba(6, 182, 212, 0.1)'},
                    {'range': [15000, 35000], 'color': 'rgba(99, 102, 241, 0.1)'},
                    {'range': [35000, 60000], 'color': 'rgba(168, 85, 247, 0.1)'}
                ]
            }
        ))
        fig.update_layout(
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font={'color': "#ffffff", 'family': "Inter"},
            height=280,
            margin=dict(l=20, r=20, t=50, b=20)
        )

        st.plotly_chart(fig, use_container_width=True)

        # -----------------------------
        # PRICE INSIGHTS
        # -----------------------------
        st.markdown("### 💡 AI Flight Insights")

        insights = []

        if flight_class == "Business":
            insights.append("Business Class: Significantly increases overall ticket cost, reflecting premium lounge access and seat comfort.")

        if stops == 0:
            insights.append("Non-stop Journey: Generally commands a higher fare due to convenience and minimal travel time.")

        if days_left < 5:
            insights.append("Urgent Booking Alert: Booking less than 5 days prior to departure usually causes price spikes. Plan ahead to save.")

        if duration > 10:
            insights.append("Layover / Long Duration: Flights exceeding 10 hours frequently feature lower rates due to layovers and waiting times.")
            
        if days_left >= 30:
            insights.append("Early Bird Discount: Booking more than 30 days in advance unlocks lower base fares across most carriers.")

        if len(insights) == 0:
            insights.append("Normal Fares: Parameters suggest a standard pricing model for this route.")

        for i in insights:
            st.markdown(
                f"""
                <div style="
                    background: rgba(99, 102, 241, 0.06);
                    border-left: 4px solid #6366f1;
                    border-radius: 8px;
                    padding: 14px 18px;
                    margin-bottom: 12px;
                    color: #e2e8f0;
                    font-size: 14px;
                    display: flex;
                    align-items: center;
                    gap: 12px;
                ">
                    <span style="font-size: 18px;">💡</span>
                    <span>{i}</span>
                </div>
                """,
                unsafe_allow_html=True
            )

    else:
        st.error("Model file not found. Save your trained model as 'flight_model.pkl'")

# -----------------------------
# GRAPHICS / VISUAL SPACING
# -----------------------------
st.markdown("---")

# -----------------------------
# FOOTER
# -----------------------------
st.markdown(
    """
    <div style="text-align: center; margin-top: 50px; padding: 25px; color: #64748b; font-size: 14px; border-top: 1px solid rgba(255,255,255,0.05);">
        <p>🚀 Powered by advanced <b>Machine Learning</b> + <b>Streamlit</b></p>
        <p style="font-size: 12px; opacity: 0.7;">© 2026 Flight Price Prediction System. All rights reserved.</p>
    </div>
    """,
    unsafe_allow_html=True
)
