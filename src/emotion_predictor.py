import cv2
import numpy as np
from tensorflow.keras.models import load_model

model = load_model("models/emotion_model.h5")

EMOTIONS = ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"]

def predict_emotion(face_img):
    gray = cv2.cvtColor(face_img, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (48, 48))
    normalized = resized / 255.0
    reshaped = normalized.reshape(1, 48, 48, 1)
    preds = model.predict(reshaped, verbose=0)
    idx = np.argmax(preds)
    return EMOTIONS[idx], preds[0][idx]
