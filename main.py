import cv2
import threading
from PIL import Image
from transformers import pipeline
import torch

import os

# 1. Models Load (Local or Cloud) - EMOTION ONLY
emotion_model_path = "models/emotion" if os.path.exists("models/emotion/model.safetensors") else "dima806/facial_emotions_image_detection"

print(f"Loading Emotion Model from: {emotion_model_path}")
print("Mode: Maximum Accuracy Emotion Detection")
emotion_pipe = pipeline("image-classification", model=emotion_model_path)

cap = cv2.VideoCapture(0)
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# Global variables for results
latest_result = "Analyzing..."
is_processing = False

def predict_ai(face_img):
    global latest_result, is_processing
    try:
        # PIL Image mein convert karein
        pil_img = Image.fromarray(cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB))
        
        # Emotion Only
        emo_preds = emotion_pipe(pil_img) # Returns list of dicts [{'label': 'happy', 'score': 0.9}, ...]
        top_emo = emo_preds[0]['label']
        score = emo_preds[0]['score']
        
        # Mapping for better names
        emo_map = {
            "happy": "Excited/Happy 😊",
            "sad": "Sad/Crying 😢",
            "angry": "Angry 😡",
            "surprise": "Shocked/Surprised 😲",
            "fear": "Scared 😨",
            "neutral": "Calm 😐",
            "disgust": "Disgusted 🤢"
        }
        
        mood = emo_map.get(top_emo, top_emo)
        conf = f"{score*100:.1f}%"
        latest_result = f"Mood: {mood} ({conf})"
    except:
        pass
    is_processing = False

while True:
    ret, frame = cap.read()
    if not ret: break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
        
        # AI Processing (Threaded for speed)
        if not is_processing:
            is_processing = True
            face_crop = frame[y:y+h, x:x+w]
            threading.Thread(target=predict_ai, args=(face_crop,)).start()

        # UI Display
        cv2.putText(frame, latest_result, (x, y-15), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    cv2.imshow("Expert Face AI (Ultra Fast)", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'): break

cap.release()
cv2.destroyAllWindows()