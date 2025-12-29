from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
import tensorflow as tf
import numpy as np
from PIL import Image
import io

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

model = tf.keras.models.load_model("currency_model")

IMG_SIZE = 224
CLASS_INDEX = {
    '10': 0,
    '100': 1,
    '20': 2,
    '200': 3,
    '2000': 4,
    '50': 5,
    '500': 6
}

LABELS = [None] * len(CLASS_INDEX)
for label, idx in CLASS_INDEX.items():
    LABELS[idx] = label

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    img_bytes = await file.read()
    img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    img = img.resize((IMG_SIZE, IMG_SIZE))

    x = np.array(img) / 255.0
    x = np.expand_dims(x, axis=0)

    preds = model.predict(x)[0]
    idx = int(np.argmax(preds))

    return {
        "label": LABELS[idx],
        "confidence": float(preds[idx])
    }
