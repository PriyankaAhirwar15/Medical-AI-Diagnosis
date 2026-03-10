# 🩺 Medical Diagnosis AI: Pneumonia Detection
A professional Deep Learning project that uses Computer Vision to detect Pneumonia from Chest X-ray images.

## 🚀 Features
- **Deep Learning Model:** Built using TensorFlow & Keras (CNN).
- **FastAPI Backend:** A high-performance API to serve the model.
- **Streamlit Frontend:** A user-friendly web interface for doctors.

## 🛠️ How to Run
1. Install requirements: `pip install -r requirements.txt`
2. Start the API: `uvicorn app:app --reload`
3. Start the Website: `streamlit run frontend.py`

# 🩺 Medical Diagnosis AI: Pneumonia Detection
[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)
[![Deep Learning](https://img.shields.io/badge/Framework-TensorFlow-orange.svg)](https://tensorflow.org)
[![API](https://img.shields.io/badge/API-FastAPI-green.svg)](https://fastapi.tiangolo.com)

A professional-grade Computer Vision system designed to assist medical professionals in identifying **Pneumonia** from Chest X-ray images using Deep Learning.

## 📌 Project Overview
Pneumonia is a significant health risk globally. This project provides an automated tool to analyze medical imagery, reducing the time required for diagnosis and helping doctors prioritize urgent cases.



### 🔬 Technical Stack
* **Computer Vision:** Convolutional Neural Networks (CNN) built with **TensorFlow/Keras**.
* **Backend:** **FastAPI** for high-performance model serving.
* **Frontend:** **Streamlit** for a clean, interactive user interface.
* **Preprocessing:** **OpenCV** for medical image normalization.

## 📂 Project Structure
```text
├── data/               # X-ray images (NORMAL vs PNEUMONIA)
├── models/             # Saved trained .h5 models
├── app.py              # FastAPI Backend
├── frontend.py         # Streamlit Web Interface
├── model.py            # CNN Architecture Blueprint
├── requirements.txt    # Project dependencies
└── README.md           # Documentation

🚀 How to Run Locally
1. Clone the repository
Bash
git clone [https://github.com/YOUR_USERNAME/Medical-AI-Diagnosis.git](https://github.com/YOUR_USERNAME/Medical-AI-Diagnosis.git)
cd Medical-AI-Diagnosis
2. Set up a Virtual Environment
Bash
python -m venv venv
source venv/bin/activate  # On Windows use `venv\Scripts\activate`
3. Install Dependencies
Bash
pip install -r requirements.txt
4. Start the Application
You need to run two terminals:

Terminal 1 (API): uvicorn app:app --reload

Terminal 2 (Web App): streamlit run frontend.py

📊 Results
The model achieves high accuracy by using Transfer Learning and Binary Crossentropy loss. It provides a probability score (Confidence) along with the diagnosis.