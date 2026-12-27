
import tensorflow as tf
import numpy as np
import json
import os

from pathlib import Path

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score
)

import matplotlib.pyplot as plt
import seaborn as sns


# ==========================================
# CONFIGURATION
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parent

MODEL_PATH = PROJECT_ROOT / "models" / "best_model.keras"
CLASS_PATH = PROJECT_ROOT / "models" / "class_names.json"
TEST_DIR = PROJECT_ROOT / "dataset" / "test"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 16


# ==========================================
# CREATE OUTPUT DIRECTORY
# ==========================================

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ==========================================
# CHECK REQUIRED FILES
# ==========================================

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model not found: {MODEL_PATH}"
    )

if not CLASS_PATH.exists():
    raise FileNotFoundError(
        f"Class names file not found: {CLASS_PATH}"
    )

if not TEST_DIR.exists():
    raise FileNotFoundError(
        f"Test dataset not found: {TEST_DIR}"
    )


# ==========================================
# LOAD MODEL
# ==========================================

print("\nLoading AgroVision-AI model...")

model = tf.keras.models.load_model(MODEL_PATH)

with open(CLASS_PATH, "r") as f:
    class_names = json.load(f)

print("\nMODEL LOADED SUCCESSFULLY!")

print("Number of classes:", len(class_names))
print("Input shape:", model.input_shape)
print("Output shape:", model.output_shape)


# ==========================================
# LOAD TEST DATASET
# ==========================================

print("\nLoading test dataset...")

test_dataset = tf.keras.utils.image_dataset_from_directory(
    str(TEST_DIR),
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="int",
    shuffle=False
)

dataset_classes = test_dataset.class_names

if dataset_classes != class_names:
    raise ValueError(
        "Class order mismatch between model class names "
        "and test dataset folders."
    )

print("\nTest classes:", len(dataset_classes))


# ==========================================
# MODEL PREDICTION
# ==========================================

print("\nRunning model evaluation...")

y_true = np.concatenate([
    labels.numpy()
    for images, labels in test_dataset
])

if len(y_true) == 0:
    raise ValueError("Test dataset contains no images.")

predictions = model.predict(
    test_dataset,
    verbose=1
)

if predictions.shape[1] != len(class_names):
    raise ValueError(
        "Model output classes do not match class names."
    )

y_pred = np.argmax(
    predictions,
    axis=1
)


# ==========================================
# ACCURACY
# ==========================================

accuracy = accuracy_score(
    y_true,
    y_pred
)

print("\n================================")
print(" AGROVISION-AI TEST RESULTS")
print("================================")

print(f"\nTest Accuracy: {accuracy * 100:.2f}%")

print("Total Test Images:", len(y_true))


# ==========================================
# CLASSIFICATION REPORT
# ==========================================

report = classification_report(
    y_true,
    y_pred,
    labels=list(range(len(class_names))),
    target_names=class_names,
    digits=4,
    zero_division=0
)

print("\nCLASSIFICATION REPORT\n")

print(report)

with open(
    OUTPUT_DIR / "classification_report.txt",
    "w"
) as f:

    f.write(
        "AGROVISION-AI CLASSIFICATION REPORT\n\n"
    )

    f.write(
        f"Test Accuracy: {accuracy * 100:.2f}%\n\n"
    )

    f.write(report)


# ==========================================
# CONFUSION MATRIX
# ==========================================

print("\nGenerating confusion matrix...")

cm = confusion_matrix(
    y_true,
    y_pred,
    labels=list(range(len(class_names)))
)

plt.figure(figsize=(18, 14))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Greens",
    xticklabels=class_names,
    yticklabels=class_names
)

plt.title(
    "AgroVision-AI Confusion Matrix"
)

plt.xlabel("Predicted Class")

plt.ylabel("Actual Class")

plt.xticks(rotation=90)

plt.yticks(rotation=0)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "confusion_matrix.png",
    dpi=300
)

plt.close()


# ==========================================
# SAVE ACCURACY
# ==========================================

with open(
    OUTPUT_DIR / "accuracy.txt",
    "w"
) as f:

    f.write(
        f"Test Accuracy: {accuracy * 100:.2f}%\n"
    )


# ==========================================
# FINAL REPORT
# ==========================================

print("\n================================")
print(" EVALUATION COMPLETED")
print("================================")

print("\nGenerated files:")

print("1. outputs/classification_report.txt")

print("2. outputs/confusion_matrix.png")

print("3. outputs/accuracy.txt")

print("\nAgroVision-AI evaluation completed!")
