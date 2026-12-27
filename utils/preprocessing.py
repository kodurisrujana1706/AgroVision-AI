
import tensorflow as tf
import numpy as np
from PIL import Image

# Image configuration
IMG_SIZE = 224


def preprocess_image(image):

    """
    Preprocess crop leaf image for disease prediction.
    """

    # Convert image to RGB
    image = image.convert("RGB")

    # Resize image
    image = image.resize((IMG_SIZE, IMG_SIZE))

    # Convert image into NumPy array
    image_array = np.array(
        image,
        dtype=np.float32
    )

    # Add batch dimension
    image_array = np.expand_dims(
        image_array,
        axis=0
    )

    return image_array
