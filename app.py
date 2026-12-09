# PPE Detection App
# Lab Assignment 2 - Object detection with a fine-tuned YOLO11n model
# This app takes an image, runs our model and shows the detected objects.

import os
import io

import streamlit as st
import pandas as pd
from PIL import Image
from ultralytics import YOLO


# Settings
# If best.pt is not in the folder, the app downloads it from Hugging Face Hub.
# Change MODEL_REPO to your own model repo (or set it in the Space settings).
LOCAL_MODEL = "best.pt"
MODEL_REPO = os.environ.get("MODEL_REPO", "your-username/ppe-yolo11n")
MODEL_FILE = "best.pt"


st.set_page_config(page_title="PPE Detection", page_icon="🦺", layout="wide")


# We use cache so the model is loaded only one time, not on every click
@st.cache_resource
def load_model():
    if os.path.exists(LOCAL_MODEL):
        path = LOCAL_MODEL
    else:
        from huggingface_hub import hf_hub_download
        # HF_TOKEN is only needed if the model repo is private
        token = os.environ.get("HF_TOKEN")
        path = hf_hub_download(repo_id=MODEL_REPO, filename=MODEL_FILE, token=token)
    return YOLO(path)


st.title("🦺 Construction PPE Detection")
st.write(
    "Upload a photo from a construction site. The model finds helmets, vests, "
    "gloves, boots, goggles, people and forklifts. It also finds missing PPE "
    "(for example *no_helmet*)."
)
st.caption("Model: YOLO11n fine-tuned on the Ultralytics Construction-PPE dataset (best.pt)")

# Sidebar settings
st.sidebar.header("Settings")
conf = st.sidebar.slider("Confidence threshold", 0.05, 0.95, 0.25, 0.05)
iou = st.sidebar.slider("IoU threshold (NMS)", 0.1, 0.9, 0.45, 0.05)

try:
    model = load_model()
except Exception as e:
    st.error(f"Could not load the model: {e}")
    st.stop()

st.sidebar.write("Classes the model knows:")
st.sidebar.write(", ".join(model.names.values()))

uploaded = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png", "bmp", "webp"])

if uploaded is None:
    st.info("Please upload an image to start.")
    st.stop()

# Read the image and convert to RGB (png files can have 4 channels)
image = Image.open(uploaded).convert("RGB")

col1, col2 = st.columns(2)
with col1:
    st.subheader("Original image")
    st.image(image, use_container_width=True)

# Run the detection
with st.spinner("Detecting objects..."):
    results = model.predict(image, conf=conf, iou=iou, imgsz=640, verbose=False)
    result = results[0]

# result.plot() gives a BGR numpy array, so we flip it to RGB
plotted = result.plot()[:, :, ::-1]
output_image = Image.fromarray(plotted)

with col2:
    st.subheader("Detection result")
    st.image(output_image, use_container_width=True)

# Make a table with all detections
rows = []
for box in result.boxes:
    class_id = int(box.cls[0])
    x1, y1, x2, y2 = box.xyxy[0].tolist()
    rows.append({
        "Class": model.names[class_id],
        "Confidence": round(float(box.conf[0]), 3),
        "x1": int(x1), "y1": int(y1), "x2": int(x2), "y2": int(y2),
    })

total = len(rows)
speed = result.speed["preprocess"] + result.speed["inference"] + result.speed["postprocess"]

m1, m2 = st.columns(2)
m1.metric("Total detected objects", total)
m2.metric("Processing time", f"{speed:.0f} ms")

if total > 0:
    df = pd.DataFrame(rows).sort_values("Confidence", ascending=False)

    st.subheader("Objects per class")
    counts = df["Class"].value_counts().rename_axis("Class").reset_index(name="Count")
    st.dataframe(counts, hide_index=True)

    st.subheader("All detections (labels and confidence scores)")
    st.dataframe(df, hide_index=True, use_container_width=True)
else:
    st.warning("No objects found. You can try a lower confidence threshold.")

# Download button for the result image
buffer = io.BytesIO()
output_image.save(buffer, format="PNG")
st.download_button(
    label="Download result image",
    data=buffer.getvalue(),
    file_name="detection_result.png",
    mime="image/png",
)
