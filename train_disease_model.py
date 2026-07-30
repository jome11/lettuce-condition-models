import numpy as np
import os
import joblib
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from imblearn.over_sampling import SMOTE

DATA_DIR = "disease_dataset_cropped"
CLASSES = os.listdir(DATA_DIR)
IMG_SIZE = (224, 224)
BATCH_SIZE = 32

print("Classes found:", CLASSES)

print("Loading MobileNetV2...")
feature_extractor = MobileNetV2(input_shape=IMG_SIZE + (3,),
                                 include_top=False,
                                 pooling='avg',
                                 weights='imagenet')

# Collect just the file paths + labels first (cheap, no images loaded yet)
filepaths = []
labels = []
for label in CLASSES:
    folder = os.path.join(DATA_DIR, label)
    for fname in os.listdir(folder):
        filepaths.append(os.path.join(folder, fname))
        labels.append(label)

print(f"Total images to process: {len(filepaths)}")

# Process in batches: load a small batch of images, extract features, discard the raw pixels
all_features = []
all_labels = []

for i in range(0, len(filepaths), BATCH_SIZE):
    batch_paths = filepaths[i:i + BATCH_SIZE]
    batch_labels = labels[i:i + BATCH_SIZE]

    batch_images = []
    for path in batch_paths:
        try:
            img = load_img(path, target_size=IMG_SIZE)
            arr = img_to_array(img)
            batch_images.append(arr)
        except Exception as e:
            print(f"Skipped {path}: {e}")
            continue

    if not batch_images:
        continue

    batch_array = np.array(batch_images)
    batch_array = preprocess_input(batch_array)
    batch_features = feature_extractor.predict(batch_array, verbose=0)

    all_features.append(batch_features)
    all_labels.extend(batch_labels[:len(batch_images)])

    if (i // BATCH_SIZE) % 20 == 0:
        print(f"Processed {i + len(batch_images)} / {len(filepaths)} images...")

features = np.vstack(all_features)
y = np.array(all_labels)
print("Final feature shape:", features.shape)

X_train, X_test, y_train, y_test = train_test_split(
    features, y, test_size=0.2, stratify=y, random_state=42)
print("Train/test sizes:", len(X_train), len(X_test))

print("Balancing with SMOTE...")
smote = SMOTE(k_neighbors=3, random_state=42)
X_train_bal, y_train_bal = smote.fit_resample(X_train, y_train)
print("Balanced train size:", len(X_train_bal))

print("Training LinearSVC (fast, scales well to large datasets)...")
base_clf = LinearSVC(C=1.0, max_iter=5000)
clf = CalibratedClassifierCV(base_clf, cv=3)
clf.fit(X_train_bal, y_train_bal)

print("Evaluating...")
y_pred = clf.predict(X_test)
print(classification_report(y_test, y_pred))

joblib.dump(clf, "lettuce_disease_model.pkl")
print("Model saved as lettuce_disease_model.pkl")