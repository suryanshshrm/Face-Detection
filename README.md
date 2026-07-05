# Real-Time Face Detection and Emotion Recognition

A computer vision project that detects faces in real-time and classifies human emotions using deep learning.

## Project Overview
This project uses OpenCV for face detection and a pre-trained Convolutional Neural Network model to recognize facial emotions from webcam input. It can identify 7 different emotions: Angry, Disgust, Fear, Happy, Sad, Surprise, and Neutral.

The project includes both a Python script and a Jupyter Notebook for flexibility.

## Technologies Used
- *OpenCV*: For real-time face detection and video capture
- *TensorFlow / Keras*: For loading and running the emotion classification model
- *NumPy*: For numerical operations and array handling
- *Haar Cascade Classifier*: Pre-trained model for face detection

## Files in this Repository
- face.py - Python script to run face and emotion detection
- FaceDetection.ipynb - Jupyter Notebook version with step-by-step explanation
- emotion.h5 - Trained Keras model for emotion prediction
