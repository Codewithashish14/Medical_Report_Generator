import os
import numpy as np
from PIL import Image
import tensorflow as tf

# Paths
MODEL_PATH = os.path.join("models", "xray_model.h5")
IMG_PATH = os.path.join("data", "val", "disease", "disease_0000.png")

print("Building model architecture...")

# 1. Build architecture exactly like training
from src.model import build_model
model = build_model(img_size=128, num_classes=2)

print("Loading weights only (NOT full model)...")

# 2. Load weights inside the .h5 file (ignores broken Lambda layer)
try:
    model.load_weights(MODEL_PATH)
    print("Weights loaded successfully.")
except Exception as e:
    print("Failed to load weights:", e)
    exit()

model.summary()

# 3. Prepare image
img = Image.open(IMG_PATH).convert("L").resize((128, 128))
arr = np.array(img).astype("float32") / 255.0
arr = np.stack([arr, arr, arr], axis=-1)[None, ...]

print("Running prediction...")
pred = model.predict(arr)

print("Prediction vector:", pred)
cls = int(pred.argmax())
classes = ["disease", "normal"]
print("Predicted class:", classes[cls], "| Probability:", float(pred[0, cls]))

# 4. Save clean Keras model (no Lambda issues)
model.save("models/xray_model.keras")
print("Saved clean model → models/xray_model.keras")
