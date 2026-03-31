import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
import os

# ── Page Config ─────────────────────────────────────────────
st.set_page_config(page_title="Calories Predictor 🔥", page_icon="🔥", layout="wide")

# =============================================================================
# TRAIN MODEL (NO CACHE for safety)
# =============================================================================
def train_model():
    file_path = os.path.join(os.path.dirname(__file__), "calories.csv")
    df = pd.read_csv(file_path)

    # Cleaning
    df = df.dropna()
    df = df.drop_duplicates()

    # Drop ID
    if "User_ID" in df.columns:
        df = df.drop("User_ID", axis=1)

    # Target
    target = "Calories"
    X = df.drop(target, axis=1)
    y = df[target]

    # Encode categorical
    X = pd.get_dummies(X, drop_first=True)

    # Scaling
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42
    )

    # Model
    model = RandomForestRegressor()
    model.fit(X_train, y_train)

    return model, scaler, X.columns.tolist()


# Load model
try:
    model, scaler, feature_names = train_model()
    models_ready = True
except Exception as e:
    st.error(f"❌ Error: {e}")
    models_ready = False


# =============================================================================
# SIDEBAR INPUT UI (PRO STYLE)
# =============================================================================
st.sidebar.title("⚙️ Enter Details")

if models_ready:
    gender = st.sidebar.selectbox("Gender", ["Male", "Female"])
    age = st.sidebar.slider("Age", 10, 80, 25)
    height = st.sidebar.slider("Height (cm)", 120, 220, 170)
    weight = st.sidebar.slider("Weight (kg)", 30, 150, 70)
    duration = st.sidebar.slider("Duration (min)", 1, 120, 30)
    heart_rate = st.sidebar.slider("Heart Rate", 60, 200, 100)
    body_temp = st.sidebar.slider("Body Temp (°C)", 35.0, 42.0, 37.0)

    predict_btn = st.sidebar.button("🔥 Predict")

# =============================================================================
# MAIN UI
# =============================================================================
st.title("🔥 Calories Burn Prediction App")
st.markdown("### Smart Fitness Prediction using Machine Learning")

st.markdown("---")

if not models_ready:
    st.stop()

# Prepare input
if predict_btn:

    user_input = {
        "Gender": gender,
        "Age": age,
        "Height": height,
        "Weight": weight,
        "Duration": duration,
        "Heart_Rate": heart_rate,
        "Body_Temp": body_temp
    }

    input_df = pd.DataFrame([user_input])

    # Encode
    input_df = pd.get_dummies(input_df)

    # Match training columns
    for col in feature_names:
        if col not in input_df.columns:
            input_df[col] = 0

    input_df = input_df[feature_names]

    # Scale
    input_scaled = scaler.transform(input_df)

    # Predict
    prediction = model.predict(input_scaled)[0]

    # =============================================================================
    # RESULT UI (PRO)
    # =============================================================================
    st.markdown("## 🎯 Prediction Result")

    col1, col2 = st.columns(2)

    with col1:
        st.metric(label="🔥 Calories Burned", value=f"{round(prediction,2)} kcal")

    with col2:
        if prediction < 100:
            st.success("💡 Light Activity")
        elif prediction < 300:
            st.info("💪 Moderate Activity")
        else:
            st.warning("🔥 High Intensity Activity")

    st.markdown("---")

    # 📊 Chart
    st.subheader("📊 Visualization")
    fig, ax = plt.subplots()
    ax.bar(["Calories"], [prediction])
    ax.set_title("Calories Burned")
    st.pyplot(fig)

    # 💡 Feature Importance
    st.subheader("💡 Feature Importance")

    importance = model.feature_importances_

    imp_df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": importance
    }).sort_values(by="Importance", ascending=False)

    fig2, ax2 = plt.subplots()
    ax2.barh(imp_df["Feature"], imp_df["Importance"])
    ax2.invert_yaxis()
    st.pyplot(fig2)

    st.markdown("---")
    st.caption("⚠️ Prediction is for educational purposes only.")

else:
    st.info("👈 Enter details in sidebar and click Predict")