from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
import yt_dlp
import torch
import os
import numpy as np
import librosa
import datetime

# --- NEW: Import both functions from your video analyzer ---
from video_analyzer import analyze_video_content, analyze_static_image
from model_definitions import AudioCNN, extract_mel_spectrogram

# --- 1. Initialize FastAPI App & CORS ---
app = FastAPI(title="Deepfake Detection API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- 2. Load Models at Startup ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
audio_model = AudioCNN().to(device)
audio_model.load_state_dict(torch.load("models/best_model.pth", map_location=device))
audio_model.eval()
print("PyTorch audio model loaded successfully.")

# --- 3. Define Request Body ---
class AnalyzeRequest(BaseModel):
    url: str

# --- 4. Create the /analyze Endpoint (UPDATED) ---
@app.post("/analyze")
async def analyze_media(request: AnalyzeRequest):
    
    # --- A. Download Media & Extract Metadata ---
    download_path = "temp_media.%(ext)s"
    ydl_opts = {'outtmpl': download_path, 'quiet': True}
    
    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(request.url, download=True)
            filename = ydl.prepare_filename(info)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to download or process URL: {repr(e)}")

    # --- B. NEW: Check if the downloaded file is a static image ---
    file_extension = info.get('ext', '').lower()
    is_image = file_extension in ['jpg', 'jpeg', 'png', 'webp']

    # --- C. Prepare the Response Object ---
    response = {"source_url": request.url}
    try:
        title = info.get('title', 'N/A')
        uploader = info.get('uploader', 'N/A')
        duration = info.get('duration')
        
        upload_date_str = info.get('upload_date', 'N/A')
        formatted_date = 'N/A'
        if upload_date_str and len(upload_date_str) == 8:
            formatted_date = datetime.datetime.strptime(upload_date_str, '%Y%m%d').strftime('%B %d, %Y')
            
        response["metadata"] = {
            "title": title,
            "uploader": uploader,
            "upload_date": formatted_date,
            "duration": f"{duration // 60}m {duration % 60}s" if duration else "N/A (Image)"
        }
    except Exception as e:
        response["metadata"] = {"error": f"Metadata extraction failed: {repr(e)}"}

    
    # --- D. NEW: Run different logic based on file type ---
    if is_image:
        # --- PATH 1: STATIC IMAGE LOGIC ---
        
        # 1. Set Audio to N/A
        response["audio_analysis"] = {
            "result": "N/A",
            "confidence": "This is a static image."
        }
        
        # 2. Run Image Analysis
        try:
            img_result, img_confidence = analyze_static_image(filename)
            response["video_analysis"] = { # We reuse the 'video_analysis' field for the UI
                "result": img_result,
                "confidence": img_confidence
            }
            # 3. Set Overall Assessment
            if "Fake" in img_result:
                response["overall_assessment"] = "High Risk of Manipulation"
                response["assessment_color"] = "text-red-400"
            else:
                response["overall_assessment"] = "Likely Authentic"
                response["assessment_color"] = "text-green-400"
                
        except Exception as e:
            response["video_analysis"] = {"error": f"Image analysis failed: {repr(e)}"}
            response["overall_assessment"] = "Inconclusive"
            response["assessment_color"] = "text-yellow-400"
    
    else:
        # --- PATH 2: VIDEO/AUDIO LOGIC (Original Code) ---
        
        # 1. Run Audio Analysis
        audio_is_fake = False
        try:
            fixed_length = 64000
            waveform, sr = librosa.load(filename, sr=16000)
            if len(waveform) > fixed_length: waveform = waveform[:fixed_length]
            else: waveform = np.pad(waveform, (0, fixed_length - len(waveform)), 'constant')
            
            spectrogram = extract_mel_spectrogram(waveform, sr)
            input_tensor = torch.tensor(spectrogram, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(device)
            
            with torch.no_grad():
                output = audio_model(input_tensor)
                probabilities = torch.nn.functional.softmax(output, dim=1)
                confidence, predicted_idx = torch.max(probabilities, 1)
            
            labels = {1: 'Bonafide (Real)', 0: 'Spoof (Fake)'}
            result_text = labels[predicted_idx.item()]
            if predicted_idx.item() == 0: audio_is_fake = True
            
            response["audio_analysis"] = {
                "result": result_text,
                "confidence": f"{confidence.item()*100:.2f}%"
            }
        except Exception as e:
            response["audio_analysis"] = {"error": f"Audio analysis failed: {repr(e)}"}

        # 2. Run Video Analysis
        video_is_fake = False
        try:
            video_result, video_confidence = analyze_video_content(filename)
            if "Fake" in video_result: video_is_fake = True
            
            response["video_analysis"] = {
                "result": video_result,
                "confidence": video_confidence
            }
        except Exception as e:
            response["video_analysis"] = {"error": f"Video analysis failed: {repr(e)}"}

        # 3. Set Overall Assessment
        if audio_is_fake or video_is_fake:
            response["overall_assessment"] = "High Risk of Manipulation"
            response["assessment_color"] = "text-red-400"
        elif not response["audio_analysis"].get("error") and not response["video_analysis"].get("error"):
            response["overall_assessment"] = "Likely Authentic"
            response["assessment_color"] = "text-green-400"
        else:
            response["overall_assessment"] = "Inconclusive"
            response["assessment_color"] = "text-yellow-400"

    # --- E. Clean Up Downloaded File ---
    if os.path.exists(filename):
        os.remove(filename)

    return response