import json
from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Engine Predictive Maintenance", page_icon="⚙️")
st.title("Engine Predictive Maintenance")
st.write("Enter engine sensor readings to estimate the recorded engine-condition class.")

model_path = Path("artifacts/best_model.joblib")
if not model_path.exists():
    st.error("Model artifact not found. Run the training pipeline first.")
    st.stop()
model = joblib.load(model_path)
metadata = json.loads(Path("artifacts/model_metadata.json").read_text())
features = metadata["features"]

defaults = {
    "Engine rpm": 800.0, "Lub oil pressure": 3.3, "Fuel pressure": 6.7,
    "Coolant pressure": 2.3, "lub oil temp": 78.0, "Coolant temp": 78.0
}
with st.form("sensor_form"):
    values = {}
    cols = st.columns(2)
    for i, feature in enumerate(features):
        with cols[i % 2]:
            values[feature] = st.number_input(feature, value=defaults[feature], format="%.4f")
    submitted = st.form_submit_button("Predict engine condition")

if submitted:
    X = pd.DataFrame([values], columns=features)   # user inputs saved into a dataframe
    st.write("Input saved as dataframe:")
    st.dataframe(X)
    prediction = int(model.predict(X)[0])
    st.subheader(f"Predicted class: {prediction}")
    if hasattr(model, "predict_proba"):
        probability = float(model.predict_proba(X)[0][1])
        st.metric("Probability of class 1", f"{probability:.1%}")
    st.info("Interpret class 0/1 using the dataset owner's label definition. Do not use this prototype as the sole basis for safety-critical maintenance decisions.")
