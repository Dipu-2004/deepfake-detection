# 1. Start from an official Python base image
FROM python:3.10-slim

# 2. Set the working directory inside the container
WORKDIR /app

# 3. Install system dependencies for OpenCV and audio
RUN apt-get update && apt-get install -y ffmpeg libsndfile1 libgl1

# 4. Copy and install the dependencies
COPY requirements.txt .
# --- NEW: Upgrade pip first ---
RUN pip install --upgrade pip
# --- Now install requirements ---
RUN pip install --no-cache-dir -r requirements.txt

# 5. Copy the rest of your application code into the container
COPY . .

# 6. Tell Docker what command to run when the container starts
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]