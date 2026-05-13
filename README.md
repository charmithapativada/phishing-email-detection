# SentiShield: AI Phishing Email Detector 🛡️

SentiShield is a professional-grade machine learning application designed to detect phishing emails with high accuracy. It features a robust Python backend and a stunning, light-pink themed modern web interface.

## ✨ Features

- **Advanced ML Pipeline**: Uses Scikit-learn with a combined feature set (TF-IDF text analysis + custom URL and urgency features).
- **Real-time Detection**: Instant analysis of email content with detailed risk scoring.
- **Premium UI**: Beautiful light-pink themed interface with glassmorphism, smooth animations, and responsive design.
- **Interactive Results**: Visual threat indicators, risk probability bars, and specific feature detection pills.
- **Ready-to-use**: Includes a synthetic data generator for immediate testing and deployment.

## 🚀 Getting Started

### 1. Prerequisites
Ensure you have Python 3.8+ installed.

### 2. Installation
Install the required dependencies:
```bash
pip install -r requirements.txt
```

### 3. Train the Model
Run the training script to generate the synthetic dataset and train the ML pipeline:
```bash
python train_model.py
```
This will create `dataset.csv` and save the trained model in `models/phishing_pipeline.pkl`.

### 4. Run the Application
Start the Flask web server:
```bash
python app.py
```

### 5. Access the App
Open your browser and navigate to:
`http://127.0.0.1:5000`

## 📁 Project Structure

- `app.py`: Flask backend server.
- `train_model.py`: Machine Learning training pipeline.
- `utils.py`: Shared feature engineering logic.
- `index.html`: The complete, self-contained frontend UI.
- `models/`: Directory containing the saved ML pipeline.
- `dataset.csv`: The training dataset.
- `test_api.py`: Script for verifying API endpoints.
- `requirements.txt`: Project dependencies.
- `README.md`: Project documentation.

## 🧠 How it Works

The model analyzes emails based on three primary criteria:
1. **Textual Content**: Uses TF-IDF to identify suspicious language patterns.
2. **URL Patterns**: Counts and analyzes links within the email body.
3. **Urgency Cues**: Detects social engineering tactics like "URGENT", "ACTION REQUIRED", etc.

---
*Developed as a high-performance cybersecurity tool.*
