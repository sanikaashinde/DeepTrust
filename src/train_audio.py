
import os
import joblib
import numpy as np

from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score
)

from audio_detector import extract_audio_features


DATA_DIR = Path("data/raw/audio")
MODEL_DIR = Path("outputs/models")
MODEL_PATH = MODEL_DIR / "audio_deepfake_model.pkl"

EXTENSIONS = {".wav", ".flac", ".ogg"}

X = []
y = []

labels = {
    "fake": 0,
    "real": 1
}

print("Starting Audio Dataset Processing...")

for folder, label in labels.items():

    folder_path = DATA_DIR / folder

    if not folder_path.exists():
        raise FileNotFoundError(
            f"Dataset folder not found: {folder_path}"
        )

    files = [
        p for p in folder_path.rglob("*")
        if p.suffix.lower() in EXTENSIONS
    ]

    print(f"{folder}: {len(files)} audio files")

    for file in files:
        try:
            features, _ = extract_audio_features(str(file))
            X.append(features)
            y.append(label)

        except Exception as error:
            print(f"Skipped {file.name}: {error}")


X = np.asarray(X, dtype=np.float32)
y = np.asarray(y)

if len(X) == 0:
    raise ValueError("No valid audio files found.")

if len(np.unique(y)) != 2:
    raise ValueError("Both real and fake audio are required.")

if min(np.bincount(y)) < 2:
    raise ValueError("At least 2 files per class are required.")

print("\nDataset processed:", X.shape)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining Audio Detection Model...")

model = RandomForestClassifier(
    n_estimators=200,
    max_depth=20,
    min_samples_split=4,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

predictions = model.predict(X_test)
probabilities = model.predict_proba(X_test)[:, 1]

accuracy = accuracy_score(y_test, predictions)

print("\n========== AUDIO MODEL RESULTS ==========")
print("Accuracy:", round(accuracy * 100, 2), "%")
print("\nClassification Report:")
print(classification_report(
    y_test,
    predictions,
    target_names=["Fake", "Real"],
    zero_division=0
))

print("Confusion Matrix:")
print(confusion_matrix(y_test, predictions))

if len(np.unique(y_test)) == 2:
    print("ROC-AUC:", round(
        roc_auc_score(y_test, probabilities), 4
    ))

MODEL_DIR.mkdir(parents=True, exist_ok=True)

joblib.dump(model, MODEL_PATH)

print("\nModel saved successfully:", MODEL_PATH)
