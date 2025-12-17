import cv2
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array
from tensorflow.keras.applications.xception import preprocess_input

# --- 1. Load the model once ---
# This model object will be imported into main.py
print("Loading Keras video model...")
video_model = load_model("models/model_fine_final.h5")
print("Keras video model loaded.")

class_names = ["Spoof (Fake)", "Bonafide (Real)"]

# --- 2. Define helper functions ---
def extract_frames(video_path, frame_skip=10):
    cap = cv2.VideoCapture(video_path)
    frames = []
    count = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        if count % frame_skip == 0:
            frames.append(frame)
        count += 1
    cap.release()
    return frames

def preprocess_frame(frame):
    frame = cv2.resize(frame, (299, 299))
    frame = img_to_array(frame)
    frame = np.expand_dims(frame, axis=0)
    frame = preprocess_input(frame)
    return frame

# --- 3. Main analysis function ---
def analyze_video_content(video_path):
    """
    Analyzes a video file and returns the prediction and confidence.
    """
    frames = extract_frames(video_path, frame_skip=15)
    if not frames:
        return "No frames extracted", 0.0

    predictions = []
    for frame in frames:
        x = preprocess_frame(frame)
        probs = video_model.predict(x, verbose=0)
        predictions.append(probs[0])
    
    avg_pred = np.mean(np.array(predictions), axis=0)
    predicted_class_idx = np.argmax(avg_pred)
    
    result = class_names[predicted_class_idx]
    confidence = avg_pred[predicted_class_idx] * 100
    
    return result, f"{confidence:.2f}%"

# ... (all your existing code: load_model, class_names, extract_frames, preprocess_frame, analyze_video_content) ...

# --- 4. NEW: Main function for static images ---
def analyze_static_image(image_path):
    """
    Analyzes a single static image file and returns the prediction.
    """
    frame = cv2.imread(image_path)
    if frame is None:
        raise ValueError(f"Could not read image file at {image_path}")

    # Reuse your existing preprocessing function
    x = preprocess_frame(frame) 
    
    # Run prediction
    probs = video_model.predict(x, verbose=0)
    
    avg_pred = probs[0] # No averaging needed, just one prediction
    predicted_class_idx = np.argmax(avg_pred)
    
    result = class_names[predicted_class_idx]
    confidence = avg_pred[predicted_class_idx] * 100
    
    return result, f"{confidence:.2f}%"