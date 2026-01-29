import streamlit as st
import pandas as pd
import numpy as np
import joblib
from datetime import datetime
from pathlib import Path

st.set_page_config(page_title="IPL 1st Innings Score Predictor", layout="wide")

st.image(
    "https://upload.wikimedia.org/wikipedia/en/thumb/8/84/Indian_Premier_League_Official_Logo.svg/1200px-Indian_Premier_League_Official_Logo.svg.png",
    width=1100,   
    caption="Indian Premier League",
    #use_column_width=True
)

#  pkl fil paths 
MODEL_DIR = Path("models")   # or "../models" depending on your structure

MODEL_PATH       = MODEL_DIR / "ipl_final_score_predictor_best.pkl"
SCALER_PATH      = MODEL_DIR / "scaler.pkl"
OHE_PATH         = MODEL_DIR / "onehot_encoder.pkl"
VENUE_AVG_PATH   = MODEL_DIR / "venue_full_avg_dict.pkl"
BATTING_AVG_PATH = MODEL_DIR / "batting_recent_avg_dict.pkl"   # optional

# Load all saved artifacts 

@st.cache_resource
def load_artifacts():
    try:
        model  = joblib.load(MODEL_PATH)
        scaler = joblib.load(SCALER_PATH) if SCALER_PATH.exists() else None
        ohe    = joblib.load(OHE_PATH)    if OHE_PATH.exists() else None
        
        venue_avg   = joblib.load(VENUE_AVG_PATH)   if VENUE_AVG_PATH.exists()   else {}
        batting_avg = joblib.load(BATTING_AVG_PATH) if BATTING_AVG_PATH.exists() else {}
        
        return model, scaler, ohe, venue_avg, batting_avg
    except Exception as e:
        st.error(f"Loading failed:\n{e}\n\nMake sure all .pkl files exist.")
        st.stop()

model, scaler, ohe, venue_avg_dict, batting_avg_dict = load_artifacts()

#  fields selections
TEAMS = [
    'Chennai Super Kings', 'Delhi Capitals', 'Gujarat Titans',
    'Kolkata Knight Riders', 'Lucknow Super Giants', 'Mumbai Indians',
    'Punjab Kings', 'Rajasthan Royals', 'Royal Challengers Bengaluru',
    'Sunrisers Hyderabad'
]

VENUES = [
    'M Chinnaswamy Stadium', 'Eden Gardens', 'Wankhede Stadium',
    'MA Chidambaram Stadium', 'Arun Jaitley Stadium', 'Narendra Modi Stadium',
    'Rajiv Gandhi International Stadium', 'Sawai Mansingh Stadium',
    'Punjab Cricket Association IS Bindra Stadium',
    'Himachal Pradesh Cricket Association Stadium'
]

CITIES = ['Bengaluru', 'Kolkata', 'Mumbai', 'Chennai', 'Delhi',
          'Ahmedabad', 'Hyderabad', 'Jaipur', 'Mohali', 'Lucknow']

TOSS_DECISIONS = ['bat', 'field']

#   streamlit UI 
st.title("🏏 IPL First Innings Final Score Predictor")
st.caption("Using CatBoost model • based on situation after ~12 overs")

col1, col2, col3 = st.columns(3)

with col1:
    season = st.number_input("Season", 2008, 2026, 2025)
    batting_team = st.selectbox("Batting team", TEAMS)
    bowling_team = st.selectbox("Bowling team", TEAMS)

with col2:
    venue = st.selectbox("Venue", VENUES)
    city = st.selectbox("City", CITIES)
    toss_decision = st.selectbox("Toss decision", TOSS_DECISIONS)

with col3:
    runs_after_12 = st.number_input("Runs after 12 overs", 40, 140, 85)
    wickets_after_12 = st.number_input("Wickets after 12 overs", 0, 8, 2)

# Derived features 

current_rr        = runs_after_12 / 12.0
wickets_in_hand   = 10 - wickets_after_12
projected_same_rr = runs_after_12 + (current_rr * 8.0)  # remaining 8 overs
batted_first      = 1 if toss_decision == 'bat' else 0

st.markdown("**Features that will be used by the model**")
st.info(f"""
Current RR: {current_rr:.2f}  
Wickets in hand: {wickets_in_hand}  
Projected same RR: ≈{int(projected_same_rr)}  
Venue historical avg: {venue_avg_dict.get(venue, "missing")}  
Batting team recent avg: {batting_avg_dict.get(batting_team, "missing")}
""")

#  Prediction 
if st.button("Predict Final Score", type="primary", use_container_width=True):

    # 1. Create input row
    data = {
        'season': season,
        'runs_after_12': runs_after_12,
        'wickets_after_12': wickets_after_12,
        'current_rr': current_rr,
        'wickets_in_hand': wickets_in_hand,
        'projected_same_rr': projected_same_rr,
        'venue': venue,
        'batting_team': batting_team,
        'bowling_team': bowling_team,
        'toss_decision': toss_decision,
        'city': city,
        'batted_first': batted_first,
        'venue_full_avg': venue_avg_dict.get(venue, 165.0),
        'batting_recent_avg': batting_avg_dict.get(batting_team, 165.0),
    }

    df_pred = pd.DataFrame([data])

    # 2. Apply OneHotEncoding (same as training)
    if ohe is None:
        st.error("OneHotEncoder not found → cannot make prediction")
        st.stop()

    cat_cols = ['venue', 'batting_team', 'bowling_team', 'toss_decision', 'city']
    cat_encoded = ohe.transform(df_pred[cat_cols])
    cat_df = pd.DataFrame(cat_encoded, columns=ohe.get_feature_names_out(cat_cols))

    # 3. Numerical columns
    num_cols = [
        'season', 'runs_after_12', 'wickets_after_12',
        'current_rr', 'wickets_in_hand', 'projected_same_rr',
        'venue_full_avg', 'batting_recent_avg', 'batted_first'
    ]

    num_df = df_pred[num_cols]

    # 4. Scale numerical features
    if scaler is None:
        st.warning("Scaler not found → using raw numbers (predictions may be inaccurate)")
        num_scaled_df = num_df
    else:
        num_scaled = scaler.transform(num_df)
        num_scaled_df = pd.DataFrame(num_scaled, columns=num_cols)

    # 5. Combine
    X_pred = pd.concat([num_scaled_df.reset_index(drop=True),
                        cat_df.reset_index(drop=True)], axis=1)

    # 6. Make prediction
    try:
        pred = model.predict(X_pred)[0]
        pred_rounded = round(pred)
        st.success(f"**Predicted first innings total: {pred_rounded} runs** 🏏")
        st.balloons()
    except Exception as e:
        st.error(f"Prediction error:\n{str(e)}")
        st.info("Common causes:\n• Column names/order don't match training\n• Missing engineered features\n• OHE/scaler not saved")

#  Footer 
st.markdown("---")
st.caption("Created by Chinthaka Nawarthne ")
st.caption(f"Last updated: {datetime.now().strftime('%Y-%m-%d')}")
st.caption("CatBoost model • trained on historical IPL data")