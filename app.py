from fastapi import FastAPI, File, UploadFile
import tensorflow as tf
import numpy as np
import cv2
from io import BytesIO
from PIL import Image

# 1. Create the API app
app = FastAPI(title="Medical Diagnosis AI")

# 2. Load the AI Brain we saved earlier
model = tf.keras.models.load_model('models/medical_ai_model.h5')

# 3. Create a 'Welcome' page
@app.get("/")
def home():
    return {"status": "AI Doctor is Online", "message": "Please upload a Chest X-ray image."}

# 4. Create the 'Diagnosis' page (The 'Predict' endpoint)
@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    # Read the image the user uploaded
    data = await file.read()
    image = Image.open(BytesIO(data)).convert('RGB')
    
    # Resize it to 150x150 (the same size our AI studied)
    image = image.resize((150, 150))
    img_array = np.array(image) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    
    # Ask the AI for its opinion
    prediction = model.predict(img_array)
    
    # If the number is > 0.5, it's Pneumonia; otherwise, it's Normal
    result = "PNEUMONIA" if prediction[0][0] > 0.5 else "NORMAL"
    
    return {
        "diagnosis": result,
        "confidence": float(prediction[0][0])
    }