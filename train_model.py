
import tensorflow as tf
import matplotlib.pyplot as plt
import json
from pathlib import Path


# ==========================================
# AGROVISION-AI CONFIGURATION
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parent

DATASET_PATH = PROJECT_ROOT / "dataset"

TRAIN_DIR = DATASET_PATH / "train"
VAL_DIR = DATASET_PATH / "validation"

MODEL_DIR = PROJECT_ROOT / "models"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

MODEL_PATH = MODEL_DIR / "best_model.keras"
CLASS_PATH = MODEL_DIR / "class_names.json"

IMG_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 10


# ==========================================
# CREATE DIRECTORIES
# ==========================================

MODEL_DIR.mkdir(
    parents=True,
    exist_ok=True
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ==========================================
# CHECK DATASET
# ==========================================

if not TRAIN_DIR.exists():
    raise FileNotFoundError(
        f"Training dataset not found: {TRAIN_DIR}"
    )

if not VAL_DIR.exists():
    raise FileNotFoundError(
        f"Validation dataset not found: {VAL_DIR}"
    )


# ==========================================
# LOAD TRAINING DATASET
# ==========================================

print("\nLoading training dataset...")

train_data = tf.keras.utils.image_dataset_from_directory(
    str(TRAIN_DIR),
    image_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    label_mode="int",
    shuffle=True
)


# ==========================================
# LOAD VALIDATION DATASET
# ==========================================

print("\nLoading validation dataset...")

val_data = tf.keras.utils.image_dataset_from_directory(
    str(VAL_DIR),
    image_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    label_mode="int",
    shuffle=False
)


# ==========================================
# GET DISEASE CLASS NAMES
# ==========================================

class_names = train_data.class_names

print("\nDisease Classes:", class_names)

if val_data.class_names != class_names:
    raise ValueError(
        "Training and validation class order mismatch!"
    )

if not class_names:
    raise ValueError("No disease classes found!")


# ==========================================
# SAVE CLASS NAMES
# ==========================================

with open(CLASS_PATH, "w", encoding="utf-8") as file:

    json.dump(
        class_names,
        file,
        indent=4
    )

print("\nClass names saved successfully!")


# ==========================================
# IMPROVE PERFORMANCE
# ==========================================

AUTOTUNE = tf.data.AUTOTUNE

train_data = train_data.prefetch(
    buffer_size=AUTOTUNE
)

val_data = val_data.prefetch(
    buffer_size=AUTOTUNE
)


# ==========================================
# BUILD CNN MODEL
# ==========================================

model = tf.keras.Sequential([

    tf.keras.layers.Input(
        shape=(IMG_SIZE, IMG_SIZE, 3)
    ),

    tf.keras.layers.Rescaling(1./255),

    tf.keras.layers.Conv2D(
        32, 3, activation="relu"
    ),

    tf.keras.layers.MaxPooling2D(),

    tf.keras.layers.Conv2D(
        64, 3, activation="relu"
    ),

    tf.keras.layers.MaxPooling2D(),

    tf.keras.layers.Conv2D(
        128, 3, activation="relu"
    ),

    tf.keras.layers.MaxPooling2D(),

    tf.keras.layers.Flatten(),

    tf.keras.layers.Dense(
        128, activation="relu"
    ),

    tf.keras.layers.Dropout(0.5),

    tf.keras.layers.Dense(
        len(class_names),
        activation="softmax"
    )

])


# ==========================================
# COMPILE MODEL
# ==========================================

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)


# ==========================================
# DISPLAY MODEL STRUCTURE
# ==========================================

model.summary()


# ==========================================
# SAVE BEST MODEL
# ==========================================

checkpoint = tf.keras.callbacks.ModelCheckpoint(
    filepath=str(MODEL_PATH),
    monitor="val_accuracy",
    save_best_only=True,
    mode="max",
    verbose=1
)


# ==========================================
# TRAIN MODEL
# ==========================================

print("\nStarting AgroVision-AI training...")

history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=EPOCHS,
    callbacks=[checkpoint]
)


# ==========================================
# SAVE TRAINING HISTORY
# ==========================================

history_data = {
    key: [float(value) for value in values]
    for key, values in history.history.items()
}

history_path = OUTPUT_DIR / "training_history.json"

with open(history_path, "w", encoding="utf-8") as file:

    json.dump(
        history_data,
        file,
        indent=4
    )

print("\nTraining history saved:", history_path)


# ==========================================
# TRAINING COMPLETED
# ==========================================

print("\n================================")
print(" TRAINING COMPLETED")
print("================================")

print("Best model saved:", MODEL_PATH)
print("Class names saved:", CLASS_PATH)


# ==========================================
# PLOT ACCURACY
# ==========================================

plt.figure(figsize=(10, 6))

plt.plot(
    history.history["accuracy"],
    label="Training Accuracy"
)

plt.plot(
    history.history["val_accuracy"],
    label="Validation Accuracy"
)

plt.xlabel("Epochs")
plt.ylabel("Accuracy")

plt.title(
    "AgroVision-AI Model Accuracy"
)

plt.legend()

plt.grid(True, alpha=0.3)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "training_accuracy.png",
    dpi=300
)

plt.close()


# ==========================================
# PLOT LOSS
# ==========================================

plt.figure(figsize=(10, 6))

plt.plot(
    history.history["loss"],
    label="Training Loss"
)

plt.plot(
    history.history["val_loss"],
    label="Validation Loss"
)

plt.xlabel("Epochs")
plt.ylabel("Loss")

plt.title(
    "AgroVision-AI Model Loss"
)

plt.legend()

plt.grid(True, alpha=0.3)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "training_loss.png",
    dpi=300
)

plt.close()


# ==========================================
# FINAL MESSAGE
# ==========================================

print("\nGenerated training files:")

print("1. outputs/training_history.json")
print("2. outputs/training_accuracy.png")
print("3. outputs/training_loss.png")

print("\nAgroVision-AI model training completed successfully!")
