import gradio as gr
import tensorflow as tf
import numpy as np
import json
import gdown
import os
from tensorflow.keras.preprocessing import image
from PIL import Image

# ── Download model & class names from Google Drive ────────────────────────────
MODEL_FILE_ID = "11EGswsG3ouzNd5RZJ7lMi0VJ7kMQ1G2O"
CLASS_NAMES_FILE_ID = "1uV8VDfrmXXkBegfnFecwYgGbSaOap2u3"

if not os.path.exists("pretrained_lung_model.keras"):
    print("Downloading model...")
    gdown.download(f"https://drive.google.com/uc?id={MODEL_FILE_ID}", "pretrained_lung_model.keras", quiet=False)

if not os.path.exists("lung_class_names.json"):
    print("Downloading class names...")
    gdown.download(f"https://drive.google.com/uc?id={CLASS_NAMES_FILE_ID}", "lung_class_names.json", quiet=False)

# ── Load model & class names ──────────────────────────────────────────────────
model = tf.keras.models.load_model("pretrained_lung_model.keras")

with open("lung_class_names.json", "r") as f:
    class_names = json.load(f)

print("Class names:", class_names)


# ── Config ────────────────────────────────────────────────────────────────────
IMG_HEIGHT = 180
IMG_WIDTH = 180

# ── Predict function ──────────────────────────────────────────────────────────
def predict_lung(img):
    if isinstance(img, str):
        img = Image.open(img)

    img_resized = img.resize((IMG_WIDTH, IMG_HEIGHT))
    img_array = image.img_to_array(img_resized)
    img_array = np.expand_dims(img_array, axis=0)

    prediction = model.predict(img_array)
    res = prediction[0][0]

    if res > 0.5:
        predicted_class = "Normal"
    else:
        predicted_class = "COVID"

    confidence = float(res) if predicted_class == "Normal" else float(1 - res)

    return {
        predicted_class: confidence,
        ("COVID" if predicted_class == "Normal" else "Normal"): 1 - confidence
    }

# ── Gradio UI ─────────────────────────────────────────────────────────────────
with gr.Blocks() as interface:
    gr.Markdown("# 🫁 COVIDScan-AI")
    gr.Markdown("Upload a chest X-ray image and the model will predict **COVID** or **Normal**.")

    with gr.Row():
        input_image = gr.Image(type="pil", label="Upload X-ray")
        output_label = gr.Label(num_top_classes=2, label="Prediction")

    predict_btn = gr.Button("🔍 Predict", variant="primary")
    predict_btn.click(fn=predict_lung, inputs=input_image, outputs=output_label)

    gr.Markdown("### 📌 Example Images")
    with gr.Row():
        with gr.Column():
            gr.Markdown("**🔴 COVID Example**")
            gr.Image(value="examples/covid.png", type="pil", interactive=False)
            gr.Button("Use COVID Example").click(
                fn=lambda: Image.open("examples/covid.png"),
                outputs=input_image
            )

        with gr.Column():
            gr.Markdown("**🟢 Normal Example**")
            gr.Image(value="examples/normal.png", type="pil", interactive=False)
            gr.Button("Use Normal Example").click(
                fn=lambda: Image.open("examples/normal.png"),
                outputs=input_image
            )

interface.launch()
