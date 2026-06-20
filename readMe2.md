# Arabic Sign Language Recognition System

## Overview

This project is a real-time Arabic Sign Language Recognition System that uses Computer Vision and Deep Learning techniques to recognize Arabic hand signs and convert them into readable Arabic text.

The system captures hand gestures through a webcam, extracts hand landmarks using MediaPipe, and classifies the detected signs using a TensorFlow-based neural network model.

---

# Features

* Real-time Arabic sign recognition using a webcam
* Hand landmark extraction using MediaPipe Hands
* Deep Learning-based classification using TensorFlow/Keras
* Arabic text rendering support
* Modular architecture for training and deployment
* Easy integration with future web or mobile applications

---

# Technologies Used

* Python 3.10+
* OpenCV
* MediaPipe
* TensorFlow / Keras
* NumPy
* Scikit-learn
* Matplotlib
* Pillow
* Arabic Reshaper
* Python-Bidi

---

# Dataset

The model is trained using the RGB Arabic Alphabets Sign Language Dataset available on Kaggle:
Download : 
https://www.kaggle.com/datasets/muhammadalbrham/rgb-arabic-alphabets-sign-language-dataset

The dataset contains images representing Arabic sign language alphabet gestures used for training and evaluation.

---

# Project Structure

sign_language-v2/

├── data/

├── models/

├── src/

│ ├── data_preparation.py

│ ├── train_model.py

│ └── gesture_detector.py

├── main.py

├── run_pipeline.py

├── requirements.txt

└── README.md

---

# System Workflow

1. Data Collection
2. Data Preparation
3. Hand Landmark Extraction using MediaPipe
4. Feature Normalization
5. Neural Network Training
6. Real-Time Gesture Recognition
7. Arabic Text Generation

---

# Installation

Create a virtual environment:

```bash
python -m venv .venv
```

Activate the environment:

```bash
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

# Running the Project

Run the real-time recognition system:

```bash
python main.py
```

Train the model:

```bash
python src/train_model.py
```

Run the complete pipeline:

```bash
python run_pipeline.py
```

---

# Future Improvements

* Support additional Arabic signs and symbols
* Improve model accuracy using larger datasets
* Sentence-level recognition
* Web application integration
* Mobile application deployment
* Speech synthesis for recognized text

---

# Authors

Graduation Project

Arabic Sign Language Recognition System
