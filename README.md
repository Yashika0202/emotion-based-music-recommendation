# Real-Time Webcam-Based Facial Emotion Recognition & Music Recommendation System

A lightweight, real-time affective computing pipeline built with Python, OpenCV (`CAP_DSHOW`), and DeepFace (FER-2013 CNN). Maps live facial expressions onto **Russell's Circumplex Model of Affect** (Valence & Energy) and retrieves matching Hindi and English tracks using **Cosine Similarity** with a 6-frame majority-voting buffer.

## Setup & Execution
```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python main.py