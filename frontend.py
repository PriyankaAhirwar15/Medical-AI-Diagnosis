import streamlit as st
import requests
from PIL import Image

# 1. Set the Title of our Website
st.set_page_config(page_title="Medical AI Diagnosis", layout="centered")
st.title("🩺 Chest X-Ray Diagnosis AI")
st.write("Upload a lung X-ray below to check for signs of Pneumonia.")

# 2. Create the Upload Box
uploaded_file = st.file_uploader("Choose an X-ray image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Show the image to the user
    image = Image.open(uploaded_file)
    st.image(image, caption='Uploaded X-ray', use_container_width=True)
    
    st.write("---")
    
    # 3. Create a 'Diagnose' Button
    if st.button('Click for AI Diagnosis'):
        # Send the image to our API (the app.py we built earlier)
        files = {"file": uploaded_file.getvalue()}
        response = requests.post("http://127.0.0.1:8000/predict", files=files)
        
        # 4. Show the Results
        if response.status_code == 200:
            result = response.json()
            diagnosis = result['diagnosis']
            confidence = result['confidence']
            
            if diagnosis == "PNEUMONIA":
                st.error(f"Analysis Result: {diagnosis}")
            else:
                st.success(f"Analysis Result: {diagnosis}")
            
            st.info(f"AI Confidence Score: {confidence:.2f}")
        else:
            st.error("Error: Could not connect to the AI server.")