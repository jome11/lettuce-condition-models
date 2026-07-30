import sys
import numpy as np
import joblib
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.preprocessing.image import load_img, img_to_array

IMG_SIZE = (224, 224)

print("Loading MobileNetV2...")
feature_extractor = MobileNetV2(input_shape=IMG_SIZE + (3,),
                                 include_top=False,
                                 pooling='avg',
                                 weights='imagenet')

print("Loading trained classifier...")
clf = joblib.load("lettuce_disease_model.pkl")

def predict(image_path):
    img = load_img(image_path, target_size=IMG_SIZE)
    arr = img_to_array(img)
    arr = np.expand_dims(arr, axis=0)
    arr = preprocess_input(arr)
    features = feature_extractor.predict(arr, verbose=0)
    prediction = clf.predict(features)[0]
    probabilities = clf.predict_proba(features)[0]

    # Sort classes by confidence, highest first
    results = sorted(zip(clf.classes_, probabilities), key=lambda x: x[1], reverse=True)

    print("\n" + "=" * 45)
    print(f"  IMAGE: {image_path}")
    print(f"  PREDICTION: {prediction}")
    print("=" * 45)
    print(f"  {'Class':<25} {'Confidence':>10}")
    print("-" * 45)
    for class_name, prob in results:
        bar = "#" * int(prob * 20)
        print(f"  {class_name:<25} {prob*100:>8.1f}%  {bar}")
    print("=" * 45 + "\n")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python predict_disease.py <path_to_image>")
    else:
        predict(sys.argv[1])