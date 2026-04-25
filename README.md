# NeuroDiag Wizard - Advanced MRI Brain Tumor Diagnostic Platform

NeuroDiag Wizard is a clinical-grade, AI-powered diagnostic interface designed for automated brain tumor classification from MRI axial sequences. It features a dual-engine architecture combining classical Machine Learning (SVM) with Deep Learning (CNN Transfer Learning) to provide high-accuracy preliminary screenings.

## 🚀 Core Features

### 1. Dual-Engine Diagnostic Intelligence
- **SVM Model (HOG Features)**: Utilizes Histogram of Oriented Gradients for structural feature extraction, ideal for high-contrast tumor boundaries.
- **CNN Model (Transfer Learning)**: Leveraging pre-trained deep neural networks for complex pattern recognition and superior accuracy on varied MRI scans.

### 2. Clinical Report Generation
- **Multilingual Support**: Supports diagnostic report generation in **12+ languages** including English, Hindi, Bengali, Telugu, Marathi, Tamil, Urdu, Gujarati, Kannada, Odia, Malayalam, and Punjabi.
- **Automated Narratives**: Generates clinical impressions, risk assessments (High/Moderate/Low), and medical recommendations based on classification results.

### 3. Comprehensive Patient Records
- **Metadata Integration**: Capture patient name, age, gender, and presenting symptoms.
- **Diagnostic History**: A localized database (JSON-based) to save, retrieve, and manage past reports directly within the dashboard.

### 4. Premium UX & Precision Tools
- **Wizard Interface**: A seamless 4-step workflow from setup to analysis and historical review.
- **Adaptive UI**: Built-in Light/Dark mode with system preference auto-detection.
- **Interactive Visuals**: Real-time image previews, probability distribution matrices, and confidence scores.
- **Diagnostic Recording**: Integrated screen recording tool for capturing live diagnostic sessions.
- **Productivity Shortcuts**: `[R]` for quick reload, `[C]` for clearing the workbench.

## 🛠️ Setup & Installation

### 1. Environment Configuration
Ensure Python 3.9+ is installed. Clone the repository and install dependencies:

```bash
pip install -r requirements.txt
```

### 2. Model Placement
The application expects pre-trained models in the `models/` directory:
- **SVM**: `models/svm_model.joblib` (Includes HOG + Scaler pipeline)
- **CNN**: `models/model.h5` (Keras/TensorFlow model file)

> Note: The model files are not stored in this repository due to file size and versioning constraints.
> Download the models from Google Drive and place them into the `models/` folder before running the app.

Google Drive link:
https://drive.google.com/drive/folders/1Is-OsmdJAk0SgBsBZ0HubsvOVKwCGzt4?usp=sharing

### 3. Launching the Platform
Run the Flask development server:

```bash
python app.py
```
Access the dashboard at `http://localhost:5000`.

## 📁 Project Structure

```text
├── app.py                  # Core backend with dual-model routing & report engine
├── models/                # Not included in repo; download models from Google Drive and place them here
│   ├── svm_model.joblib    # Classical ML engine
│   └── model.h5            # Deep Learning engine
├── reports/                # Local storage for saved patient JSON reports
├── static/
│   ├── css/style.css       # Premium glassmorphism design system
│   ├── js/main.js          # Wizard logic, history API, and recording tools
│   └── uploads/            # Transient storage for MRI scan processing
└── templates/
    └── index.html          # Main SPA (Single Page Application) template
```

## ⚠️ Clinical Disclaimer
This software is intended for **preliminary screening and educational purposes only**. Automated AI results must always be verified by a board-certified radiologist or neurosurgeon before making any clinical decisions.
