import cv2
from collections import deque
from face_detection import get_faces
from emotion_predictor import predict_emotion

# Smoothing buffer
prediction_buffer = deque(maxlen=10)

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    faces = get_faces(frame)

    for (x, y, w, h) in faces:

        # Ensure bounding box is inside frame
        x = max(0, x)
        y = max(0, y)
        w = max(0, w)
        h = max(0, h)

        if w == 0 or h == 0:
            continue

        face = frame[y:y+h, x:x+w]

        # Skip if face is empty
        if face.size == 0:
            continue

        emotion, confidence = predict_emotion(face)

        # Add to buffer
        prediction_buffer.append(emotion)

        # Smooth prediction (majority vote)
        if len(prediction_buffer) == prediction_buffer.maxlen:
            final_emotion = max(set(prediction_buffer), key=prediction_buffer.count)
        else:
            final_emotion = emotion

        # Draw box
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)

        # Show emotion + confidence
        cv2.putText(
            frame,
            f"{final_emotion} ({confidence*100:.1f}%)",
            (x, y-10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

    cv2.imshow("Emotion Detector", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
