# Quickstart Guide: Driver Fatigue Detection System

Welcome to the **SENTRY Driver Fatigue Intelligence** project! This guide will help you easily set up and run the real-time driver drowsiness detection dashboard on your local machine.

## Prerequisites

1. **Python**: You must have Python **3.11** or **3.12** installed on your system. 
   *(Note: Python 3.13 currently does not fully support the MediaPipe library used for face tracking).*
2. **Webcam**: A functional webcam is required for the live detection dashboard.

---

## Step-by-Step Setup

### 1. Extract the Files
Extract the provided ZIP folder and open a terminal (Command Prompt, PowerShell, or Terminal on Mac/Linux) inside the extracted `driver_fatigue_detection_system` directory.

### 2. Create a Virtual Environment (Recommended)
It is highly recommended to install dependencies inside a virtual environment to avoid conflicts.

**On Windows:**
```powershell
python -m venv .venv
.venv\Scripts\activate
```

**On Mac/Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies
Install all required packages (including OpenCV, MediaPipe, scikit-learn, and the FastAPI server):

```bash
pip install -r backend/requirements.txt
```

### 4. Start the Application
Start the backend API server which automatically serves the frontend dashboard:

```bash
uvicorn server:app --app-dir backend --host 0.0.0.0 --port 8000
```

### 5. Open the Dashboard
Once the server says it is running, open your web browser and go to:
**http://localhost:8000**

- Grant your browser permission to access your webcam.
- You will see the AI dashboard tracking your facial landmarks (eyes, mouth, head pose) in real-time, displaying your current Fatigue Score and Accident Risk!

---

## Troubleshooting

- **"No module named mediapipe"**: Ensure you are using Python 3.11 or 3.12. MediaPipe does not yet support Python 3.13.
- **Port 8000 in use**: If the server fails to start because port 8000 is taken, change the port at the end of the command in Step 4 (e.g., `--port 8080`) and visit `http://localhost:8080` instead.
- **Camera not starting**: Ensure no other application (like Zoom or Teams) is currently using your webcam. Refresh the browser page.
