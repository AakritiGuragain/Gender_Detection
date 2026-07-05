# =========================================================
# RBF SVC TRAINING PIPELINE
# ArcFace Embeddings + RBF Support Vector Classifier
# =========================================================

import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# =========================================================
# 1. LOAD ARCFACE EMBEDDINGS
# =========================================================
X = np.load("arcface_embeddings_tta.npy")
y = np.load("gender_labels_tta.npy")

print("================================")
print("DATA LOADED")
print("================================")
print("Embeddings Shape:", X.shape)
print("Labels Shape:", y.shape)

# =========================================================
# 2. TRAIN / TEST SPLIT
# =========================================================
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTrain Samples:", X_train.shape[0])
print("Test Samples :", X_test.shape[0])

# =========================================================
# 3. INITIALIZE RBF SVC
# =========================================================
svm_model = SVC(
    kernel='rbf',
    C=10,
    gamma='scale',
    probability=True
)

print("\n================================")
print("TRAINING RBF SVC...")
print("================================")

# =========================================================
# 4. TRAIN MODEL
# =========================================================
svm_model.fit(X_train, y_train)

print("\nTraining Complete.")

# =========================================================
# 5. PREDICTIONS
# =========================================================
y_pred = svm_model.predict(X_test)

# =========================================================
# 6. EVALUATION
# =========================================================
accuracy = accuracy_score(y_test, y_pred)

print("\n================================")
print("MODEL RESULTS")
print("================================")

print(f"Accuracy: {accuracy * 100:.2f}%")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# =========================================================
# 7. SAVE MODEL
# =========================================================
joblib.dump(svm_model, "gender_rbf_arcface.pkl")

print("\n================================")
print("MODEL SAVED")
print("================================")
print("Saved as: gender_rbf_arcface.pkl")