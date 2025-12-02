# ================================
# Streamlit App for Concrete Strength Prediction & Optimization
# ================================

import streamlit as st
import pandas as pd
import numpy as np
import joblib
from scipy.optimize import minimize

# -------------------------
# Load models and artifacts
# -------------------------
lr_model = joblib.load("linear_regression_model.pkl")
gbr_model = joblib.load("gradient_boosting_model.pkl")
scaler = joblib.load("scaler.pkl")
poly = joblib.load("polynomial_features.pkl")
feature_cols = joblib.load("feature_columns.pkl")

orig_features = feature_cols[:-2]  # exclude engineered ratios

# -------------------------
# Title
# -------------------------
st.title("Concrete Strength Prediction & Optimization System")
st.write("""
This app allows you to predict the compressive strength of a concrete mix and 
optimize the mix for a desired target strength while minimizing cement and superplasticizer usage.
""")

# -------------------------
# User Inputs for Prediction
# -------------------------
st.sidebar.header("Input Concrete Ingredients")
user_input = {}
for feature in orig_features:
    # Set min and max values as float
    if feature in ["slag", "ash", "superplastic"]:
        min_val = 0.0
    elif feature == "age":
        min_val = 1.0
    else:
        min_val = 50.0

    if feature == "cement":
        max_val = 540.0
    elif feature == "slag":
        max_val = 360.0
    elif feature == "ash":
        max_val = 200.0
    elif feature == "water":
        max_val = 247.0
    elif feature == "superplastic":
        max_val = 32.0
    elif feature == "coarseagg":
        max_val = 1145.0
    elif feature == "fineagg":
        max_val = 993.0
    elif feature == "age":
        max_val = 365.0
    else:
        max_val = 1000.0  # fallback

    default_val = float((min_val + max_val) / 2)

    user_input[feature] = st.sidebar.number_input(
        f"{feature}", min_value=float(min_val), max_value=float(max_val), value=default_val
    )

# Convert to DataFrame
input_df = pd.DataFrame([user_input])

# Engineer ratios
input_df['water_cement_ratio'] = input_df['water'] / (input_df['cement'] + input_df['slag'] + input_df['ash'])
input_df['binder_aggregate_ratio'] = (input_df['cement'] + input_df['slag'] + input_df['ash']) / (input_df['coarseagg'] + input_df['fineagg'])

# -------------------------
# Strength Prediction
# -------------------------
if st.button("Predict Strength"):
    pred_strength = gbr_model.predict(input_df[feature_cols])[0]
    st.success(f"Predicted Compressive Strength: {pred_strength:.2f} MPa")

# -------------------------
# Optimization Section
# -------------------------
st.sidebar.header("Concrete Mix Optimization")
target_strength = st.sidebar.number_input("Target Strength (MPa)", min_value=1.0, max_value=100.0, value=50.0)
alpha = st.sidebar.slider("Cement vs Superplasticizer Weight (alpha)", 0.0, 1.0, 0.7)

def multi_objective(mix, model, target_strength, alpha=0.7):
    mix_df = pd.DataFrame([mix], columns=orig_features)
    mix_df['water_cement_ratio'] = mix_df['water'] / (mix_df['cement'] + mix_df['slag'] + mix_df['ash'])
    mix_df['binder_aggregate_ratio'] = (mix_df['cement'] + mix_df['slag'] + mix_df['ash']) / (mix_df['coarseagg'] + mix_df['fineagg'])
    pred_strength = model.predict(mix_df[feature_cols])[0]
    penalty = max(0, target_strength - pred_strength) * 100
    cost = alpha * mix_df['cement'][0] + (1 - alpha) * mix_df['superplastic'][0]
    return cost + penalty

if st.button("Optimize Mix"):
    bounds = [
        (102.0, 540.0), (0.0, 360.0), (0.0, 200.0), (121.0, 247.0),
        (0.0, 32.0), (801.0, 1145.0), (594.0, 993.0), (1.0, 365.0)
    ]
    # Initial guess: midpoint of bounds
    x0 = np.array([(b[0] + b[1]) / 2 for b in bounds], dtype=float)

    result = minimize(
        multi_objective, x0,
        args=(gbr_model, target_strength, alpha),
        bounds=bounds,
        method='L-BFGS-B'
    )
    optimal_mix = pd.Series(result.x, index=orig_features)
    st.success(f"Optimal Mix for Target Strength {target_strength} MPa:")
    st.dataframe(optimal_mix)
    
    # Predicted strength of optimized mix
    opt_df = pd.DataFrame([optimal_mix])
    opt_df['water_cement_ratio'] = opt_df['water'] / (opt_df['cement'] + opt_df['slag'] + opt_df['ash'])
    opt_df['binder_aggregate_ratio'] = (opt_df['cement'] + opt_df['slag'] + opt_df['ash']) / (opt_df['coarseagg'] + opt_df['fineagg'])
    pred_opt_strength = gbr_model.predict(opt_df[feature_cols])[0]
    st.info(f"Predicted Compressive Strength of Optimized Mix: {pred_opt_strength:.2f} MPa")
