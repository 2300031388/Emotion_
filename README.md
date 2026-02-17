# 🎭 Emotion Recognition using CNN

A deep learning project that detects human emotions from facial expressions using a Convolutional Neural Network (CNN).  
The system performs real-time emotion prediction using a webcam.

---

## 📌 Features
- Face detection using OpenCV
- Emotion classification using CNN
- Real-time emotion prediction
- Trained on FER2013 dataset

---

## 🛠 Technologies Used
- Python
- TensorFlow / Keras
- OpenCV
- NumPy
- Matplotlib

---

## 📂 Project Structure

Emotion_recognisation/
│
├── models/
│   └── emotion_model.h5
│
├── src/
│   ├── train_model.py
│   ├── emotion_predictor.py
│   ├── face_detection.py
│   └── webcam_app.py
│
├── requirements.txt
└── README.md

---

## ▶ How to Run

1️⃣ Install dependencies:

pip install -r requirements.txt

2️⃣ Run the application:

python src/webcam_app.py


---

## 📊 Dataset
FER2013 dataset (not included due to size)

---

## 🧠 Model
The CNN model was trained to classify facial expressions into the following emotions:
- Angry
- Disgust
- Fear
- Happy
- Sad
- Surprise
- Neutral

---

## 👩‍💻 Author
Ramya
