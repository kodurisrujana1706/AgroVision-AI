
import tensorflow as tf
import numpy as np
import json
import sys
from pathlib import Path
from PIL import Image

from utils.preprocessing import preprocess_image


# ==========================================
# CONFIGURATION
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parent

MODEL_PATH = PROJECT_ROOT / "models" / "best_model.keras"
CLASS_PATH = PROJECT_ROOT / "models" / "class_names.json"

print("Loading AgroVision-AI...")


# ==========================================
# LOAD MODEL
# ==========================================

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model not found: {MODEL_PATH}"
    )

if not CLASS_PATH.exists():
    raise FileNotFoundError(
        f"Class names file not found: {CLASS_PATH}"
    )

model = tf.keras.models.load_model(MODEL_PATH)

with open(CLASS_PATH, "r") as f:
    class_names = json.load(f)

print("Model loaded successfully!")


# ==========================================
# DISEASE PREDICTION
# ==========================================

def predict_disease(image_path):

    image_path = Path(image_path)

    if not image_path.exists():
        print("Image not found!")
        return

    try:

        image = Image.open(image_path)

        image_array = preprocess_image(image)

        predictions = model.predict(
            image_array,
            verbose=0
        )[0]

        if len(predictions) != len(class_names):
            raise ValueError(
                "Model output and class names do not match."
            )

        top_indices = np.argsort(predictions)[-3:][::-1]

        print("\n================================")
        print("     AGROVISION-AI RESULTS")
        print("================================")

        for rank, index in enumerate(top_indices, 1):

            print(
                f"{rank}. {class_names[index]} "
                f"- {predictions[index] * 100:.2f}%"
            )

        predicted_index = top_indices[0]

        print(
            "\nPredicted Disease:",
            class_names[predicted_index]
        )

        print(
            f"Confidence: "
            f"{predictions[predicted_index] * 100:.2f}%"
        )

        print("================================")

    except Exception as error:

        print("Prediction error:", error)


# ==========================================
# MAIN PROGRAM
# ==========================================

if __name__ == "__main__":

    if len(sys.argv) < 2:

        print(
            "Usage: python predict.py <image_path>"
        )

    else:

        predict_disease(sys.argv[1])
