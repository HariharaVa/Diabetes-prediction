import streamlit as st
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
import time
import random

# ---------------- PAGE CONFIG ---------------- #
st.set_page_config(page_title="Diabetes Analyzer", layout="wide")

# ---------------- CSS ---------------- #
st.markdown("""
<style>

/* REMOVE TOP SPACE */
.block-container {
    padding-top: 0rem;
}

/* Background */
.stApp {
    background-color: #FFF8DC;
}

/* CENTER BOX */
.center-box {
    display: flex;
    flex-direction: column;
    justify-content: center;
    align-items: center;
    height: 75vh;
}

/* TITLE */
.title-btn {
    font-size: 42px;
    font-weight: bold;
    text-align: center;
    cursor: pointer;
    transition: all 0.3s ease;
}

/* HOVER TITLE */
.title-btn:hover {
    transform: scale(1.08);
    color: #FFB300;
}

/* SUBTITLE */
.subtitle {
    font-size: 18px;
    color: gray;
    text-align: center;
}

/* BUTTON STYLE */
div.stButton > button {
    background-color: #FFD54F;
    color: black;
    font-size: 16px;
    border-radius: 10px;
    padding: 8px 20px;
    border: none;
    transition: 0.3s;
}

/* BUTTON HOVER */
div.stButton > button:hover {
    background-color: #FFB300;
    transform: scale(1.05);
}

/* RESULT BOX (SMALL + LIGHT) */
.result {
    text-align: center;
    padding: 15px;
    border-radius: 12px;
    font-size: 20px;
    margin: 20px auto;
    width: 60%;
}

/* FLOATING BUBBLES */
.bubble {
    position: fixed;
    bottom: -100px;
    width: 12px;
    height: 12px;
    background: rgba(255, 193, 7, 0.4);
    border-radius: 50%;
    animation: rise linear infinite;
}

@keyframes rise {
    0% {transform: translateY(0);}
    100% {transform: translateY(-1000px);}
}

</style>
""", unsafe_allow_html=True)

# ---------------- SESSION ---------------- #
if "page" not in st.session_state:
    st.session_state.page = "home"

# ---------------- HOME PAGE ---------------- #
if st.session_state.page == "home":

    # bubbles
    for i in range(15):
        left = random.randint(0, 100)
        delay = random.uniform(0, 10)
        duration = random.uniform(12, 25)
        st.markdown(
            f"<div class='bubble' style='left:{left}%; animation-duration:{duration}s; animation-delay:{delay}s;'></div>",
            unsafe_allow_html=True
        )

    # clickable title
    st.markdown("""
    <div class="center-box">
        <a href="?page=predict" target="_self" style="text-decoration:none;">
            <div class="title-btn"> Diabetes Prediction System</div>
        </a>
        <div class="subtitle">ML powered diabetes prediction</div>
    </div>
    """, unsafe_allow_html=True)

    query_params = st.query_params
    if "page" in query_params and query_params["page"] == "predict":
        st.session_state.page = "predict"
        st.rerun()

# ---------------- PREDICTION PAGE ---------------- #
elif st.session_state.page == "predict":

    st.markdown("<br><br>", unsafe_allow_html=True)

    df = pd.read_csv("diabetes.csv")
    X = df.drop("Outcome", axis=1)
    y = df["Outcome"]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = LogisticRegression()
    model.fit(X_scaled, y)

    st.markdown("<h1 style='text-align:center;'>Enter Patient Details</h1>", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        st.subheader(" Patient Details")
        preg = st.slider("Pregnancies", 0, 20, 1)
        glucose = st.slider("Glucose Level", 0, 200, 100)
        bp = st.slider("Blood Pressure", 0, 150, 70)
        skin = st.slider("Skin Thickness", 0, 100, 20)

    with col2:
        st.subheader(" Medical Info")
        insulin = st.slider("Insulin", 0, 900, 80)
        bmi = st.slider("BMI", 0.0, 70.0, 25.0)
        dpf = st.slider("DPF", 0.0, 3.0, 0.5)
        age = st.slider("Age", 1, 100, 30)

    st.markdown("<br>", unsafe_allow_html=True)

    # LEFT BUTTON
    analyze = st.button(" Analyze Now")

    if analyze:

        progress = st.progress(0)
        percent = st.empty()

        for i in range(100):
            time.sleep(0.01)
            progress.progress(i + 1)
            percent.markdown(f"<p style='text-align:center;'>Loading... {i+1}%</p>", unsafe_allow_html=True)

        percent.empty()

        input_data = np.array([[preg, glucose, bp, skin, insulin, bmi, dpf, age]])
        input_scaled = scaler.transform(input_data)

        prediction = model.predict(input_scaled)
        probability = model.predict_proba(input_scaled)[0][1]

        if prediction[0] == 1:
            st.markdown(f"""
            <div class='result' style='background-color:#ffe5e5; color:#b30000;'>
            ⚠️ High Risk of Diabetes <br>
            Probability: {probability*100:.2f}%
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class='result' style='background-color:#e6ffe6; color:#006600;'>
            ✅ Low Risk (Healthy) <br>
            Probability: {(1-probability)*100:.2f}%
            </div>
            """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # LEFT BACK BUTTON
    if st.button(" Back"):
        st.session_state.page = "home"
        st.rerun()