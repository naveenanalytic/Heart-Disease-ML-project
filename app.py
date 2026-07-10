import streamlit as st
import pandas as pd
import joblib

model = joblib.load('KNN_heart.pkl')
scaler = joblib.load('scaler.pkl')  
expected_columns = joblib.load('columns.pkl')

st.title("Heart Disease Prediction App")
st.markdown("Provide the following information to predict the likelihood of heart disease:")


age = st.slider("Age", 1, 100, 30)
se = st.selectbox("Sex", ["Male", "Female"])
chestpain = st.selectbox("Chest Pain Type", ["ATA", "NAP", "TA", "ASY"])  
resting_bp = st.slider("Resting Blood Pressure (mm Hg)", 80, 200, 100)  
cholesterol = st.slider("Cholesterol (mg/dl)", 100, 600, 180)
fasting_bs = st.selectbox("Fasting Blood Sugar > 120 mg/dl", ["Yes", "No"], index=1) 
resting_ecg = st.selectbox("Resting ECG Results", ["Normal", "ST-T Abnormality", "Left Ventricular Hypertrophy"])   
max_hr = st.slider("Maximum Heart Rate Achieved", 60, 220, 180) 
exercise_angina = st.selectbox("Exercise Induced Angina", ["Yes", "No"], index=1)
oldpeak = st.slider("Oldpeak (ST depression induced by exercise)", 0.0, 6.0, 0.0)
st_slope = st.selectbox("Slope of the Peak Exercise ST Segment", ["Upsloping", "Flat", "Downsloping"])  


if st.button("Predict"):
  raw_input = {
    'Age': age,
    'RestingBP': resting_bp,
    'Cholesterol': cholesterol,
    'FastingBS': 1 if fasting_bs == "Yes" else 0,
    'MaxHR': max_hr,
    'Oldpeak': oldpeak,
    'Sex_' + se: 1,
    'ChestPainType_' + chestpain: 1,
    'RestingECG_' + resting_ecg: 1,
    'ExerciseAngina_' + exercise_angina: 1,
    'ST_Slope_' + st_slope: 1
}
  input_df = pd.DataFrame([raw_input])
  for col in expected_columns:
    if col not in input_df.columns:
        input_df[col] = 0
  input_df = input_df[expected_columns]
  scaled_input = scaler.transform(input_df)
  prediction = model.predict(scaled_input)[0]

  if prediction == 1:
     st.error("The model predicts that you are likely to have heart disease. Please consult a healthcare professional for further evaluation.")
  else:
     st.success("The model predicts that you are unlikely to have heart disease. However, please consult a healthcare professional for a comprehensive assessment.")

