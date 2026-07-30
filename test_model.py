import pickle
import cv2
import numpy as np

# Load the trained model
with open("lettuce_disease_model.pkl", "rb") as f:
    model = pickle.load(f)

# Load and preprocess the image
img_path = "test_image.jpg"
img = cv2.imread(img_path)

# ⚠️ Match these exactly to what train_disease_model.py used
IMG_SIZE = (128, 128)  # change if your training size was different
img = cv2.resize(img, IMG_SIZE)
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  # if training used RGB
img = img.flatten() / 255.0  # if training normalized + flattened

# Reshape for prediction (1 sample)
img = img.reshape(1, -1)

# Predict
prediction = model.predict(img)
print("Predicted class:", prediction[0])

# If model supports probabilities
if hasattr(model, "predict_proba"):
    proba = model.predict_proba(img)
    print("Confidence scores:", proba)