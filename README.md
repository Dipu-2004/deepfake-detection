Multi-Modal Deepfake Detection System 🕵️‍♂️



A full-stack web application that detects audio, video, and image deepfakes from social media URLs.



🚀 Features



Multi-Modal Analysis: Detects manipulation in both audio (voice cloning) and video (face swaps).



Social Media Integration: Works directly with URLs from YouTube, Twitter, etc.



Advanced AI Models: - Audio: Custom PyTorch CNN trained on ASVspoof 2019 (95.9% F1-Score).



Video: Fine-tuned XceptionNet.



Easy Deployment: Fully containerized with Docker.



🛠️ Tech Stack



Frontend: HTML5, Tailwind CSS



Backend: Python, FastAPI



AI/ML: PyTorch, TensorFlow/Keras, Librosa, OpenCV



DevOps: Docker



📦 How to Run



1\. Prerequisites



Docker Desktop installed and running.



Python 3.10+ (if running without Docker).



2\. Setup



Clone the repository:

```bash

git clone https://www.google.com/search?q=https://github.com/yourusername/deepfake-detection-project.git

cd deepfake-detection-project

```



3\. Download Models



Note: The model files are not included in this repo due to size.



Create a folder named models inside the backend directory.



Place your trained best\_audio\_model.pth and model\_fine\_final.h5 files there.



4\. Run with Docker



```bash

cd backend

docker build -t deepfake-api .

docker run --rm -p 8000:8000 --name deepfake-server deepfake-api

```



5\. Use the App



Open frontend/index.html in your browser.



📊 Results



The audio model successfully overcame a 90:10 data imbalance in the ASVspoof dataset using a WeightedRandomSampler, achieving a final 95.9% F1-Score on the bonafide class.



📜 License



MIT

