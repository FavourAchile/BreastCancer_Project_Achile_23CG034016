import streamlit as st
import joblib
import numpy as np
import os

# This finds the exact folder where app.py is sitting
base_dir = os.path.dirname(os.path.abspath(__file__))

# This joins that folder with the model folder and file name
model_path = os.path.join(base_dir, 'model', 'breast_cancer_model.pkl')
scaler_path = os.path.join(base_dir, 'model', 'scaler.pkl')

# Now load them using the full paths
model = joblib.load(model_path)
scaler = joblib.load(scaler_path)

# Get the directory where app.py is located
base_dir = os.path.dirname(os.path.abspath(__file__))

# Construct the absolute paths to the model files
model_path = os.path.join(base_dir, 'model', 'model/breast_cancer_model.pkl')
scaler_path = os.path.join(base_dir, 'model', 'scaler.pkl')

# Load model and scaler
model = joblib.load(model_path)
scaler = joblib.load(scaler_path)

st.title("Breast Cancer Prediction System")
st.write("Enter tumor features to predict diagnosis (Educational Purposes Only).")

# Input fields for the 5 selected features
f1 = st.number_input("Radius Mean", value=14.0)
f2 = st.number_input("Texture Mean", value=19.0)
f3 = st.number_input("Perimeter Mean", value=92.0)
f4 = st.number_input("Area Mean", value=650.0)
f5 = st.number_input("Smoothness Mean", value=0.1)

if st.button("Predict"):
    input_data = np.array([[f1, f2, f3, f4, f5]])
    scaled_data = scaler.transform(input_data)
    prediction = model.predict(scaled_data)
    
    result = "Malignant" if prediction[0] == 1 else "Benign"

    st.subheader(f"The tumor is predicted to be: {result}")



