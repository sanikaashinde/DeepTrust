
from pathlib import Path
import tempfile
import json

import streamlit as st
import torch
import numpy as np
import cv2

from PIL import Image, ImageOps

from src.resnet_model import ResNet50Deepfake
from src.image_preprocessor import ImagePreprocessor
from src.gradcam import GradCAM
from src.image_forensic_analyzer import ImageForensicAnalyzer


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Image Analysis | DeepTrust",
    page_icon="🔬",
    layout="wide"
)

st.title("🔬 Image Deepfake Analysis")

st.caption(
    "AI-powered image authenticity detection with "
    "ResNet50, Grad-CAM and digital forensic analysis."
)

st.divider()

ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT / "outputs" / "models" / "resnet50_deepfake.pth"

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# --------------------------------------------------
# MODEL LOADING
# --------------------------------------------------

@st.cache_resource
def load_resnet_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model checkpoint not found: {MODEL_PATH}"
        )

    model = ResNet50Deepfake(num_classes=2)

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    if isinstance(checkpoint, dict):

        if "model_state_dict" in checkpoint:
            checkpoint = checkpoint["model_state_dict"]

        elif "state_dict" in checkpoint:
            checkpoint = checkpoint["state_dict"]

        elif "model_state" in checkpoint:
            checkpoint = checkpoint["model_state"]

    if not isinstance(checkpoint, dict):
        raise ValueError(
            "Invalid model checkpoint format."
        )

    checkpoint = {
        key.replace("module.", "", 1): value
        for key, value in checkpoint.items()
    }

    model.load_state_dict(checkpoint)

    model.to(DEVICE)
    model.eval()

    return model


# --------------------------------------------------
# IMAGE PREPROCESSING
# --------------------------------------------------

preprocessor = ImagePreprocessor(image_size=224)


def preprocess_image(image_path):

    tensor = preprocessor.preprocess(image_path)

    tensor = tensor.unsqueeze(0).to(DEVICE)

    # Enable gradients for Grad-CAM
    tensor.requires_grad_(True)

    return tensor


# --------------------------------------------------
# GRAD-CAM
# --------------------------------------------------

def generate_gradcam(model, input_tensor, target_class):

    target_layer = model.model.layer4[-1]

    cam_generator = GradCAM(
        model=model,
        target_layer=target_layer,
        device=str(DEVICE)
    )

    try:

        with torch.enable_grad():

            heatmap, _ = cam_generator.generate(
                input_tensor,
                target_class=target_class
            )

        return heatmap

    finally:

        # Remove hooks after explanation
        cam_generator.remove_hooks()


def create_heatmap_overlay(image, heatmap):

    image = image.resize((224, 224))

    original = np.array(image)

    heatmap = np.uint8(
        255 * heatmap
    )

    colored_heatmap = cv2.applyColorMap(
        heatmap,
        cv2.COLORMAP_JET
    )

    colored_heatmap = cv2.cvtColor(
        colored_heatmap,
        cv2.COLOR_BGR2RGB
    )

    overlay = cv2.addWeighted(
        original,
        0.55,
        colored_heatmap,
        0.45,
        0
    )

    return overlay


# --------------------------------------------------
# FORENSIC OUTPUT CONVERSION
# --------------------------------------------------

def make_json_safe(value):

    if isinstance(value, dict):

        return {
            str(key): make_json_safe(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple)):

        return [
            make_json_safe(item)
            for item in value
        ]

    if isinstance(value, np.ndarray):

        return make_json_safe(value.tolist())

    if isinstance(value, np.generic):

        return make_json_safe(value.item())

    if isinstance(value, Path):

        return str(value)

    if isinstance(value, float):

        if not np.isfinite(value):
            return None

        return value

    if isinstance(value, (str, int, bool)) or value is None:

        return value

    return str(value)


# --------------------------------------------------
# UPLOAD SECTION
# --------------------------------------------------

st.subheader("Upload Image")

uploaded_file = st.file_uploader(
    "Choose an image for deepfake detection",
    type=["jpg", "jpeg", "png", "webp"]
)


if uploaded_file is not None:

    image_path = None

    try:

        # ------------------------------------------
        # READ IMAGE
        # ------------------------------------------

        image = Image.open(uploaded_file)

        image = ImageOps.exif_transpose(
            image
        ).convert("RGB")

        st.subheader("Uploaded Image")

        left, right = st.columns(2)

        with left:

            st.image(
                image,
                caption="Input Image",
                use_container_width=True
            )

        # ------------------------------------------
        # TEMPORARY IMAGE FILE
        # ------------------------------------------

        with tempfile.NamedTemporaryFile(
            suffix=".jpg",
            delete=False
        ) as temp_file:

            image_path = Path(temp_file.name)

            image.save(
                image_path,
                format="JPEG"
            )

        # ------------------------------------------
        # LOAD MODEL
        # ------------------------------------------

        with st.spinner("Loading ResNet50 model..."):

            model = load_resnet_model()

        # ------------------------------------------
        # PREDICTION
        # ------------------------------------------

        input_tensor = preprocess_image(image_path)

        with torch.no_grad():

            output = model(input_tensor)

            probabilities = torch.softmax(
                output,
                dim=1
            )[0]

        predicted_class = int(
            torch.argmax(probabilities).item()
        )

        class_names = {
            0: "FAKE",
            1: "REAL"
        }

        prediction = class_names[predicted_class]

        confidence = float(
            probabilities[predicted_class].item()
        )

        fake_probability = float(
            probabilities[0].item()
        )

        real_probability = float(
            probabilities[1].item()
        )

        # ------------------------------------------
        # PREDICTION RESULTS
        # ------------------------------------------

        st.divider()

        st.subheader("Prediction Results")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric(
                "Prediction",
                prediction
            )

        with col2:
            st.metric(
                "Confidence",
                f"{confidence * 100:.2f}%"
            )

        with col3:
            st.metric(
                "Model",
                "ResNet50"
            )

        if predicted_class == 0:

            st.error(
                "The model classified this image as FAKE."
            )

        else:

            st.success(
                "The model classified this image as REAL."
            )

        st.caption(
            "This is a model prediction, not definitive proof "
            "of authenticity or manipulation."
        )

        # ------------------------------------------
        # CLASS PROBABILITIES
        # ------------------------------------------

        st.subheader("Class Probabilities")

        probability_data = {
            "Fake": fake_probability,
            "Real": real_probability
        }

        st.bar_chart(probability_data)

        # ------------------------------------------
        # GRAD-CAM EXPLANATION
        # ------------------------------------------

        st.divider()

        st.subheader("Explainable AI - Grad-CAM")

        st.write(
            "Grad-CAM highlights image regions that influenced "
            "the model's prediction."
        )

        with st.spinner("Generating Grad-CAM heatmap..."):

            heatmap = generate_gradcam(
                model,
                input_tensor,
                predicted_class
            )

            overlay = create_heatmap_overlay(
                image,
                heatmap
            )

        with right:

            st.image(
                overlay,
                caption="Grad-CAM Heatmap Overlay",
                use_container_width=True
            )

        st.image(
            heatmap,
            caption="Grad-CAM Activation Map",
            clamp=True,
            use_container_width=True
        )

        # ------------------------------------------
        # DIGITAL FORENSIC ANALYSIS
        # ------------------------------------------

        st.divider()

        st.subheader("Digital Image Forensics")

        st.write(
            "Additional frequency, texture and edge-based "
            "image characteristics."
        )

        forensic_results = None

        try:

            with st.spinner("Running forensic analysis..."):

                forensic_analyzer = ImageForensicAnalyzer()

                forensic_results = forensic_analyzer.analyze(
                    image_path
                )

            forensic_results = make_json_safe(
                forensic_results
            )

            for category, result in forensic_results.items():

                with st.expander(
                    category.replace("_", " ").title(),
                    expanded=True
                ):

                    st.json(result)

            st.success(
                "Forensic analysis completed."
            )

        except Exception as forensic_error:

            st.warning(
                f"Forensic analysis could not be completed: "
                f"{forensic_error}"
            )

        # ------------------------------------------
        # ANALYSIS SUMMARY
        # ------------------------------------------

        st.divider()

        st.subheader("Analysis Summary")

        report = {
            "project": "DeepTrust",
            "analysis_type": "Image Deepfake Detection",
            "model": "ResNet50",
            "prediction": prediction,
            "confidence_percent": round(
                confidence * 100, 2
            ),
            "fake_probability_percent": round(
                fake_probability * 100, 2
            ),
            "real_probability_percent": round(
                real_probability * 100, 2
            ),
            "device": str(DEVICE),
            "forensic_analysis": forensic_results
        }

        st.json(report)

        # ------------------------------------------
        # DOWNLOAD REPORT
        # ------------------------------------------

        report_json = json.dumps(
            report,
            indent=4,
            allow_nan=False
        )

        st.download_button(
            label="Download Image Analysis Report",
            data=report_json,
            file_name="deeptrust_image_report.json",
            mime="application/json"
        )

    except Exception as error:

        st.error("Image analysis failed.")

        st.exception(error)

    finally:

        # ------------------------------------------
        # TEMPORARY FILE CLEANUP
        # ------------------------------------------

        if image_path is not None and image_path.exists():

            image_path.unlink()


else:

    st.info(
        "Upload a JPG, JPEG, PNG or WEBP image to begin analysis."
    )

    st.markdown("""
    **Analysis Pipeline**

    1. Image upload and preprocessing
    2. ResNet50 deepfake classification
    3. Fake/Real probability calculation
    4. Grad-CAM visual explanation
    5. Frequency, texture and edge analysis
    6. Downloadable forensic analysis report
    """)
