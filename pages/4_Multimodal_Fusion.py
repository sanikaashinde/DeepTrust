
import streamlit as st
import torch
import joblib
import tempfile
import os
import json
import cv2
import numpy as np
import pandas as pd
import html

from io import BytesIO
from pathlib import Path
from PIL import Image, ImageOps

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    Image as PDFImage,
    PageBreak
)

from src.resnet_model import ResNet50Deepfake
from src.image_preprocessor import ImagePreprocessor
from src.video_analyzer import VideoAnalyzer
from src.audio_detector import extract_audio_features
from src.gradcam import GradCAM
from src.image_forensic_analyzer import ImageForensicAnalyzer


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="DeepTrust - Multimodal Fusion",
    page_icon="🔬",
    layout="wide"
)

ROOT = Path(__file__).resolve().parents[1]

IMAGE_MODEL_PATH = (
    ROOT / "outputs" / "models" / "resnet50_deepfake.pth"
)

AUDIO_MODEL_PATH = (
    ROOT / "outputs" / "models" / "audio_deepfake_model.pkl"
)

EVIDENCE_DIR = (
    ROOT / "outputs" / "fusion_evidence"
)

EVIDENCE_DIR.mkdir(
    parents=True,
    exist_ok=True
)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# PAGE HEADER
# ============================================================

st.title("🔬 DeepTrust Multimodal Analysis")

st.caption(
    "Multimodal deepfake detection with Explainable AI "
    "and digital forensic evidence."
)

st.info(
    "Upload one or more files. Only successfully analyzed "
    "modalities will be included in multimodal fusion."
)

st.divider()


# ============================================================
# JSON SAFE CONVERSION
# ============================================================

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


# ============================================================
# MODEL LOADING
# ============================================================

@st.cache_resource
def load_image_model():

    if not IMAGE_MODEL_PATH.exists():

        raise FileNotFoundError(
            f"ResNet50 model not found: {IMAGE_MODEL_PATH}"
        )

    model = ResNet50Deepfake(
        num_classes=2
    )

    checkpoint = torch.load(
        IMAGE_MODEL_PATH,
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
            "Invalid ResNet50 checkpoint format."
        )

    checkpoint = {
        key.replace("module.", "", 1): value
        for key, value in checkpoint.items()
    }

    model.load_state_dict(
        checkpoint
    )

    model.to(DEVICE)

    model.eval()

    return model


@st.cache_resource
def load_audio_model():

    if not AUDIO_MODEL_PATH.exists():

        raise FileNotFoundError(
            f"Audio model not found: {AUDIO_MODEL_PATH}"
        )

    model = joblib.load(
        AUDIO_MODEL_PATH
    )

    if not hasattr(model, "predict_proba"):

        raise ValueError(
            "Audio model does not support probability prediction."
        )

    if not hasattr(model, "classes_"):

        raise ValueError(
            "Audio model class information is missing."
        )

    classes = list(model.classes_)

    if 0 not in classes or 1 not in classes:

        raise ValueError(
            "Expected audio classes: Fake=0 and Real=1."
        )

    return model


# ============================================================
# FILE HANDLING
# ============================================================

def save_upload(uploaded_file):

    suffix = Path(
        uploaded_file.name
    ).suffix.lower()

    with tempfile.NamedTemporaryFile(
        delete=False,
        suffix=suffix
    ) as temp:

        temp.write(
            uploaded_file.getvalue()
        )

        return temp.name


def safe_remove(file_path):

    if not file_path:
        return

    try:

        path = Path(file_path)

        if path.exists():
            path.unlink()

    except OSError:
        pass


# ============================================================
# PDF REPORT GENERATOR
# ============================================================

def generate_pdf_report(
    report,
    uploaded_files=None
):

    buffer = BytesIO()

    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=40,
        leftMargin=40,
        topMargin=45,
        bottomMargin=45
    )

    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        "DeepTrustTitle",
        parent=styles["Title"],
        fontSize=24,
        leading=30,
        alignment=TA_CENTER,
        textColor=colors.HexColor("#17365D"),
        spaceAfter=15
    )

    subtitle_style = ParagraphStyle(
        "DeepTrustSubtitle",
        parent=styles["Normal"],
        fontSize=11,
        leading=16,
        alignment=TA_CENTER,
        textColor=colors.HexColor("#555555"),
        spaceAfter=20
    )

    heading_style = ParagraphStyle(
        "DeepTrustHeading",
        parent=styles["Heading2"],
        textColor=colors.HexColor("#17365D"),
        spaceBefore=15,
        spaceAfter=8
    )

    body_style = styles["BodyText"]

    story = []

    def safe_text(value):

        return html.escape(
            str(value)
        )

    def add_paragraph(text, style=body_style):

        story.append(
            Paragraph(
                str(text),
                style
            )
        )

        story.append(
            Spacer(1, 7)
        )

    def add_heading(text):

        story.append(
            Paragraph(
                safe_text(text),
                heading_style
            )
        )

    def add_table(rows, widths=None):

        table = Table(
            rows,
            colWidths=widths,
            repeatRows=1
        )

        table.setStyle(
            TableStyle([
                (
                    "BACKGROUND",
                    (0, 0),
                    (-1, 0),
                    colors.HexColor("#17365D")
                ),
                (
                    "TEXTCOLOR",
                    (0, 0),
                    (-1, 0),
                    colors.white
                ),
                (
                    "FONTNAME",
                    (0, 0),
                    (-1, 0),
                    "Helvetica-Bold"
                ),
                (
                    "GRID",
                    (0, 0),
                    (-1, -1),
                    0.5,
                    colors.grey
                ),
                (
                    "BACKGROUND",
                    (0, 1),
                    (-1, -1),
                    colors.HexColor("#F3F6FA")
                ),
                (
                    "VALIGN",
                    (0, 0),
                    (-1, -1),
                    "MIDDLE"
                ),
                (
                    "LEFTPADDING",
                    (0, 0),
                    (-1, -1),
                    7
                ),
                (
                    "RIGHTPADDING",
                    (0, 0),
                    (-1, -1),
                    7
                ),
                (
                    "TOPPADDING",
                    (0, 0),
                    (-1, -1),
                    7
                ),
                (
                    "BOTTOMPADDING",
                    (0, 0),
                    (-1, -1),
                    7
                )
            ])
        )

        story.append(table)

        story.append(
            Spacer(1, 12)
        )

    def add_evidence_image(path, caption):

        if not path:
            return

        image_path = Path(path)

        if not image_path.exists():
            return

        try:

            story.append(
                PDFImage(
                    str(image_path),
                    width=4.8 * inch,
                    height=3.2 * inch,
                    kind="proportional"
                )
            )

            add_paragraph(
                safe_text(caption)
            )

        except Exception:

            add_paragraph(
                safe_text(caption)
                + ": Image could not be embedded."
            )

    # --------------------------------------------------------
    # COVER PAGE
    # --------------------------------------------------------

    story.append(
        Spacer(1, 1.0 * inch)
    )

    story.append(
        Paragraph(
            "DEEPTRUST",
            title_style
        )
    )

    story.append(
        Paragraph(
            "Explainable Multimodal Deepfake Detection "
            "and Forensic Analysis System",
            subtitle_style
        )
    )

    story.append(
        Spacer(1, 25)
    )

    add_paragraph(
        "<b>Document:</b> Multimodal Forensic Investigation Report"
    )

    add_paragraph(
        "<b>Report Type:</b> Experimental Research Prototype"
    )

    add_paragraph(
        "<b>Fusion Method:</b> Equal-weight late fusion"
    )

    if uploaded_files:

        add_heading(
            "Files Successfully Analyzed"
        )

        for modality, filename in uploaded_files.items():

            add_paragraph(
                f"<b>{safe_text(modality)}:</b> "
                f"{safe_text(filename)}"
            )

    story.append(PageBreak())

    # --------------------------------------------------------
    # EXECUTIVE SUMMARY
    # --------------------------------------------------------

    add_heading(
        "1. Executive Summary"
    )

    fake_score = (
        report.get("combined_fake_score", 0) or 0
    ) * 100

    real_score = (
        report.get("combined_real_score", 0) or 0
    ) * 100

    modalities = report.get(
        "modalities_analyzed",
        []
    )

    add_table([
        ["Measure", "Result"],

        [
            "Preliminary Classification",
            safe_text(
                report.get(
                    "final_preliminary_classification",
                    "N/A"
                )
            )
        ],

        [
            "Combined Fake Score",
            f"{fake_score:.2f}%"
        ],

        [
            "Combined Real Score",
            f"{real_score:.2f}%"
        ],

        [
            "Modalities Analyzed",
            safe_text(", ".join(modalities))
        ]

    ], [2.5 * inch, 3.8 * inch])

    add_paragraph(
        "The combined scores are calculated using the mean "
        "of fake probabilities from successfully analyzed "
        "modalities. These are experimental scores and are "
        "not calibrated probabilities."
    )

    modality_results = report.get(
        "modality_results",
        {}
    )

    # --------------------------------------------------------
    # MODALITY-WISE RESULTS
    # --------------------------------------------------------

    add_heading(
        "2. Modality-wise Results"
    )

    modality_rows = [
        [
            "Modality",
            "Prediction",
            "Fake Score",
            "Real Score"
        ]
    ]

    for modality, item in modality_results.items():

        modality_rows.append([
            safe_text(modality),

            safe_text(
                item.get("prediction", "N/A")
            ),

            f"{item.get('fake_probability', 0) * 100:.2f}%",

            f"{item.get('real_probability', 0) * 100:.2f}%"
        ])

    add_table(
        modality_rows,
        [
            1.3 * inch,
            1.5 * inch,
            1.5 * inch,
            1.5 * inch
        ]
    )

    # --------------------------------------------------------
    # IMAGE ANALYSIS
    # --------------------------------------------------------

    image_result = modality_results.get(
        "Image"
    )

    if image_result:

        add_heading(
            "3. Image Analysis and Explainable AI"
        )

        add_paragraph(
            "<b>Prediction:</b> "
            + safe_text(
                image_result.get("prediction", "N/A")
            )
        )

        add_paragraph(
            "<b>Model:</b> "
            + safe_text(
                image_result.get("model", "N/A")
            )
        )

        explainability = image_result.get(
            "explainability",
            {}
        )

        add_evidence_image(
            explainability.get("overlay"),
            "Figure 1: Grad-CAM Heatmap Overlay"
        )

        add_evidence_image(
            explainability.get("heatmap"),
            "Figure 2: Grad-CAM Heatmap"
        )

        forensic = image_result.get(
            "image_forensics",
            {}
        )

        for section, section_title in [
            ("frequency", "Frequency Analysis"),
            ("texture", "Texture Analysis"),
            ("edges", "Edge Analysis")
        ]:

            details = forensic.get(
                section,
                {}
            )

            if details:

                add_paragraph(
                    f"<b>{safe_text(section_title)}</b>"
                )

                for key, value in details.items():

                    if "visualization" not in key:

                        add_paragraph(
                            f"{safe_text(key)}: "
                            f"{safe_text(value)}"
                        )

        frequency = forensic.get(
            "frequency",
            {}
        )

        edges = forensic.get(
            "edges",
            {}
        )

        add_evidence_image(
            frequency.get("frequency_visualization"),
            "Figure 3: Image Frequency Spectrum"
        )

        add_evidence_image(
            edges.get("edge_visualization"),
            "Figure 4: Image Edge Detection"
        )

    # --------------------------------------------------------
    # VIDEO ANALYSIS
    # --------------------------------------------------------

    video_result = modality_results.get(
        "Video"
    )

    if video_result:

        add_heading(
            "4. Video Temporal Evidence"
        )

        video_fields = [
            ("Frames Analyzed", "frames_analyzed"),
            ("Temporal Variation", "temporal_variation"),
            ("Fake Frame Ratio", "fake_frame_ratio"),
            ("Faces Detected", "faces_detected")
        ]

        for label, key in video_fields:

            add_paragraph(
                f"<b>{safe_text(label)}:</b> "
                f"{safe_text(video_result.get(key, 'N/A'))}"
            )

        suspicious = video_result.get(
            "suspicious_frames",
            []
        )

        if suspicious:

            rows = [
                [
                    "Frame Number",
                    "Fake Probability",
                    "Faces"
                ]
            ]

            for frame in suspicious:

                rows.append([
                    safe_text(
                        frame.get("frame_number", "N/A")
                    ),

                    (
                        f"{frame.get('fake_probability', 0) * 100:.2f}%"
                    ),

                    safe_text(
                        frame.get("faces_detected", 0)
                    )
                ])

            add_table(
                rows,
                [
                    2 * inch,
                    2 * inch,
                    1.5 * inch
                ]
            )

        else:

            add_paragraph(
                "No analyzed frames crossed the prototype "
                "fake-probability threshold of 0.50."
            )

    # --------------------------------------------------------
    # AUDIO ANALYSIS
    # --------------------------------------------------------

    audio_result = modality_results.get(
        "Audio"
    )

    if audio_result:

        add_heading(
            "5. Audio Forensic Analysis"
        )

        add_paragraph(
            "<b>Prediction:</b> "
            + safe_text(
                audio_result.get("prediction", "N/A")
            )
        )

        add_paragraph(
            "<b>Model:</b> "
            + safe_text(
                audio_result.get("model", "N/A")
            )
        )

        audio_features = audio_result.get(
            "forensic_features",
            {}
        )

        if audio_features:

            rows = [
                ["Feature", "Value"]
            ]

            for key, value in audio_features.items():

                rows.append([
                    safe_text(key),
                    safe_text(value)
                ])

            add_table(
                rows,
                [
                    3 * inch,
                    3 * inch
                ]
            )

    # --------------------------------------------------------
    # FUSION METHOD
    # --------------------------------------------------------

    add_heading(
        "6. Multimodal Fusion Method"
    )

    add_paragraph(
        "DeepTrust uses equal-weight late fusion. The mean "
        "of fake probabilities from available modalities "
        "is used to calculate the combined fake score."
    )

    add_paragraph(
        "<b>Preliminary Classification:</b> "
        + safe_text(
            report.get(
                "final_preliminary_classification",
                "N/A"
            )
        )
    )

    # --------------------------------------------------------
    # LIMITATIONS
    # --------------------------------------------------------

    add_heading(
        "7. Limitations"
    )

    for limitation in report.get(
        "limitations",
        []
    ):

        add_paragraph(
            "&#8226; " + safe_text(limitation)
        )

    add_paragraph(
        "Video analysis uses an image-trained ResNet50 model "
        "on sampled video frames and is experimental. Image "
        "and video predictions may be correlated."
    )

    # --------------------------------------------------------
    # CONCLUSION
    # --------------------------------------------------------

    add_heading(
        "8. Conclusion"
    )

    add_paragraph(
        "This report presents the outputs of the DeepTrust "
        "multimodal deepfake detection prototype. The system "
        "combines image, video and audio analysis where "
        "available, along with explainability and forensic "
        "indicators. The results should be treated as "
        "preliminary signals only. They do not establish "
        "whether media is genuine or manipulated. Independent "
        "validation and expert forensic review are required "
        "before making such a conclusion."
    )

    story.append(
        Spacer(1, 20)
    )

    add_paragraph(
        "<b>End of Report - DeepTrust Experimental Research Prototype</b>"
    )

    doc.build(story)

    buffer.seek(0)

    return buffer.getvalue()


# ============================================================
# IMAGE ANALYSIS + GRAD-CAM
# ============================================================

def analyze_image(file_path, model):

    preprocessor = ImagePreprocessor(
        image_size=224
    )

    tensor = preprocessor.preprocess(
        file_path
    )

    tensor = tensor.unsqueeze(0).to(
        DEVICE
    )

    if tensor.shape[1] != 3:

        raise ValueError(
            "Image must contain 3 color channels."
        )

    # --------------------------------------------------------
    # PREDICTION
    # --------------------------------------------------------

    with torch.no_grad():

        output = model(tensor)

        probabilities = torch.softmax(
            output,
            dim=1
        )[0]

    fake_probability = float(
        probabilities[0].item()
    )

    real_probability = float(
        probabilities[1].item()
    )

    predicted_class = int(
        torch.argmax(probabilities).item()
    )

    prediction = (
        "FAKE"
        if predicted_class == 0
        else "REAL"
    )

    # --------------------------------------------------------
    # GRAD-CAM
    # --------------------------------------------------------

    target_layer = model.model.layer4[-1]

    cam_generator = GradCAM(
        model=model,
        target_layer=target_layer,
        device=str(DEVICE)
    )

    try:

        with torch.enable_grad():

            heatmap, _ = cam_generator.generate(
                tensor,
                target_class=predicted_class
            )

    finally:

        cam_generator.remove_hooks()

    heatmap = np.asarray(
        heatmap,
        dtype=np.float32
    )

    heatmap = np.nan_to_num(
        heatmap,
        nan=0.0,
        posinf=1.0,
        neginf=0.0
    )

    heatmap_image = np.uint8(
        np.clip(heatmap, 0, 1) * 255
    )

    heatmap_path = (
        EVIDENCE_DIR / "fusion_gradcam.png"
    )

    if not cv2.imwrite(
        str(heatmap_path),
        heatmap_image
    ):

        raise IOError(
            "Unable to save Grad-CAM heatmap."
        )

    # --------------------------------------------------------
    # GRAD-CAM OVERLAY
    # --------------------------------------------------------

    with Image.open(file_path) as image:

        original = ImageOps.exif_transpose(
            image
        ).convert("RGB")

        original = original.resize(
            (224, 224)
        )

        original_array = np.array(
            original
        )

    colored_heatmap = cv2.applyColorMap(
        heatmap_image,
        cv2.COLORMAP_JET
    )

    colored_heatmap = cv2.cvtColor(
        colored_heatmap,
        cv2.COLOR_BGR2RGB
    )

    overlay = cv2.addWeighted(
        original_array,
        0.55,
        colored_heatmap,
        0.45,
        0
    )

    overlay_path = (
        EVIDENCE_DIR / "fusion_gradcam_overlay.png"
    )

    if not cv2.imwrite(
        str(overlay_path),
        cv2.cvtColor(
            overlay,
            cv2.COLOR_RGB2BGR
        )
    ):

        raise IOError(
            "Unable to save Grad-CAM overlay."
        )

    # --------------------------------------------------------
    # IMAGE FORENSIC ANALYSIS
    # --------------------------------------------------------

    forensic_analyzer = ImageForensicAnalyzer()

    forensic_results = forensic_analyzer.analyze(
        file_path
    )

    return {
        "prediction": prediction,

        "fake_probability": fake_probability,

        "real_probability": real_probability,

        "model": "ResNet50",

        "explainability": {
            "method": "Grad-CAM",
            "target_class": prediction,
            "heatmap": str(heatmap_path),
            "overlay": str(overlay_path)
        },

        "image_forensics": make_json_safe(
            forensic_results
        )
    }


# ============================================================
# VIDEO ANALYSIS
# ============================================================

def analyze_video(file_path, model):

    analyzer = VideoAnalyzer(
        model
    )

    results = analyzer.analyze(
        file_path
    )

    if not isinstance(results, dict):

        raise ValueError(
            "Invalid video analysis response."
        )

    summary = results.get(
        "summary",
        {}
    )

    frame_predictions = results.get(
        "frame_predictions",
        []
    )

    if not isinstance(summary, dict):

        raise ValueError(
            "Video summary is missing."
        )

    if not frame_predictions:

        raise ValueError(
            "No video frames could be analyzed."
        )

    fake_probability = float(
        summary["average_fake_probability"]
    )

    if (
        not np.isfinite(fake_probability)
        or not 0 <= fake_probability <= 1
    ):

        raise ValueError(
            "Invalid video fake probability."
        )

    suspicious_frames = []

    total_faces = 0

    for item in frame_predictions:

        frame_fake_probability = float(
            item["fake_probability"]
        )

        faces = int(
            item.get("faces_detected", 0)
        )

        total_faces += faces

        if frame_fake_probability >= 0.5:

            suspicious_frames.append({
                "frame_number": int(
                    item["frame_number"]
                ),

                "fake_probability": frame_fake_probability,

                "faces_detected": faces
            })

    return {
        "prediction": str(
            summary["video_prediction"]
        ).upper(),

        "fake_probability": fake_probability,

        "real_probability": 1.0 - fake_probability,

        "frames_analyzed": int(
            summary["total_frames_analyzed"]
        ),

        "temporal_variation": float(
            summary["temporal_variation"]
        ),

        "fake_frame_ratio": float(
            summary["fake_frame_ratio"]
        ),

        "faces_detected": total_faces,

        "suspicious_frames": suspicious_frames,

        "model": (
            "Image-trained ResNet50 + temporal analysis"
        )
    }


# ============================================================
# AUDIO ANALYSIS
# ============================================================

def analyze_audio(file_path, model):

    features, forensic_report = extract_audio_features(
        file_path
    )

    features = np.asarray(
        features,
        dtype=np.float32
    )

    if features.ndim != 1 or len(features) != 42:

        raise ValueError(
            f"Expected 42 audio features, "
            f"received shape {features.shape}."
        )

    if not np.all(np.isfinite(features)):

        raise ValueError(
            "Audio features contain invalid values."
        )

    classes = list(
        model.classes_
    )

    if 0 not in classes or 1 not in classes:

        raise ValueError(
            "Expected classes: Fake=0 and Real=1."
        )

    probabilities = model.predict_proba(
        features.reshape(1, -1)
    )[0]

    fake_probability = float(
        probabilities[classes.index(0)]
    )

    real_probability = float(
        probabilities[classes.index(1)]
    )

    return {
        "prediction": (
            "FAKE"
            if fake_probability >= real_probability
            else "REAL"
        ),

        "fake_probability": fake_probability,

        "real_probability": real_probability,

        "forensic_features": make_json_safe(
            forensic_report
        ),

        "model": "Random Forest audio classifier"
    }


# ============================================================
# UPLOAD SECTION
# ============================================================

col1, col2, col3 = st.columns(3)

with col1:

    image_file = st.file_uploader(
        "Upload Image",
        type=[
            "jpg",
            "jpeg",
            "png",
            "webp"
        ],
        key="fusion_image"
    )

with col2:

    video_file = st.file_uploader(
        "Upload Video",
        type=[
            "mp4",
            "mov",
            "avi",
            "mkv"
        ],
        key="fusion_video"
    )

with col3:

    audio_file = st.file_uploader(
        "Upload Audio",
        type=[
            "wav",
            "flac",
            "ogg"
        ],
        key="fusion_audio"
    )


# ============================================================
# RUN MULTIMODAL ANALYSIS
# ============================================================

if st.button(
    "🔍 Run Multimodal Analysis",
    type="primary",
    use_container_width=True
):

    if not any([
        image_file,
        video_file,
        audio_file
    ]):

        st.warning(
            "Please upload at least one file."
        )

        st.stop()

    results = {}

    temporary_files = []

    model = None

    # --------------------------------------------------------
    # LOAD IMAGE / VIDEO MODEL
    # --------------------------------------------------------

    if image_file or video_file:

        try:

            with st.spinner(
                "Loading ResNet50 model..."
            ):

                model = load_image_model()

        except Exception as error:

            st.error(
                f"Image/Video model loading failed: {error}"
            )

    # --------------------------------------------------------
    # IMAGE ANALYSIS
    # --------------------------------------------------------

    if image_file and model is not None:

        image_path = save_upload(
            image_file
        )

        temporary_files.append(
            image_path
        )

        try:

            with st.spinner(
                "Running image and forensic analysis..."
            ):

                results["Image"] = analyze_image(
                    image_path,
                    model
                )

            st.success(
                "Image analysis completed."
            )

        except Exception as error:

            st.error(
                f"Image analysis failed: {error}"
            )

    elif image_file:

        st.warning(
            "Image analysis skipped because the image model "
            "could not be loaded."
        )

    # --------------------------------------------------------
    # VIDEO ANALYSIS
    # --------------------------------------------------------

    if video_file and model is not None:

        video_path = save_upload(
            video_file
        )

        temporary_files.append(
            video_path
        )

        try:

            with st.spinner(
                "Analyzing video frames and temporal evidence..."
            ):

                results["Video"] = analyze_video(
                    video_path,
                    model
                )

            st.success(
                "Video analysis completed."
            )

        except Exception as error:

            st.error(
                f"Video analysis failed: {error}"
            )

    elif video_file:

        st.warning(
            "Video analysis skipped because the image model "
            "could not be loaded."
        )

    # --------------------------------------------------------
    # AUDIO ANALYSIS
    # --------------------------------------------------------

    if audio_file:

        audio_path = save_upload(
            audio_file
        )

        temporary_files.append(
            audio_path
        )

        try:

            with st.spinner(
                "Extracting audio features and analyzing..."
            ):

                audio_model = load_audio_model()

                results["Audio"] = analyze_audio(
                    audio_path,
                    audio_model
                )

            st.success(
                "Audio analysis completed."
            )

        except Exception as error:

            st.error(
                f"Audio analysis failed: {error}"
            )

    # --------------------------------------------------------
    # CHECK SUCCESSFUL MODALITIES
    # --------------------------------------------------------

    if not results:

        for file_path in temporary_files:
            safe_remove(file_path)

        st.error(
            "No modality could be analyzed successfully."
        )

        st.stop()

    # --------------------------------------------------------
    # MULTIMODAL FUSION
    # --------------------------------------------------------

    fake_scores = [
        float(item["fake_probability"])
        for item in results.values()
    ]

    if not fake_scores or not np.all(
        np.isfinite(fake_scores)
    ):

        st.error(
            "Invalid modality probability values."
        )

        for file_path in temporary_files:
            safe_remove(file_path)

        st.stop()

    combined_fake = float(
        np.mean(fake_scores)
    )

    combined_real = 1.0 - combined_fake

    if combined_fake >= 0.60:

        final_prediction = "ELEVATED FAKE SIGNALS"

    elif combined_fake <= 0.40:

        final_prediction = "NO STRONG FAKE SIGNAL"

    else:

        final_prediction = "UNCERTAIN"

    # --------------------------------------------------------
    # FUSION RESULTS
    # --------------------------------------------------------

    st.divider()

    st.header(
        "Multimodal Fusion Results"
    )

    col1, col2 = st.columns(2)

    with col1:

        st.metric(
            "Combined Fake Score",
            f"{combined_fake * 100:.2f}%"
        )

    with col2:

        st.metric(
            "Combined Real Score",
            f"{combined_real * 100:.2f}%"
        )

    if final_prediction == "ELEVATED FAKE SIGNALS":

        st.error(
            final_prediction
        )

    elif final_prediction == "NO STRONG FAKE SIGNAL":

        st.success(
            final_prediction
        )

    else:

        st.warning(
            final_prediction
        )

    st.caption(
        "Preliminary prototype classification using "
        "experimental thresholds of 0.40 and 0.60."
    )

    # --------------------------------------------------------
    # MODALITY-WISE RESULTS
    # --------------------------------------------------------

    st.divider()

    st.subheader(
        "Modality-wise Analysis"
    )

    chart_rows = []

    for modality, item in results.items():

        fake_percent = (
            item["fake_probability"] * 100
        )

        real_percent = (
            item["real_probability"] * 100
        )

        chart_rows.append({
            "Modality": modality,
            "Fake (%)": round(fake_percent, 2),
            "Real (%)": round(real_percent, 2)
        })

        with st.expander(
            f"{modality} Analysis",
            expanded=True
        ):

            st.write(
                "**Prediction:**",
                item["prediction"]
            )

            st.write(
                f"Fake Probability: {fake_percent:.2f}%"
            )

            st.write(
                f"Real Probability: {real_percent:.2f}%"
            )

            st.write(
                "**Model:**",
                item["model"]
            )

            # --------------------------------------------
            # IMAGE EVIDENCE
            # --------------------------------------------

            if "explainability" in item:

                st.markdown(
                    "### Explainable AI - Grad-CAM"
                )

                st.image(
                    item["explainability"]["overlay"],
                    caption="Grad-CAM Heatmap Overlay",
                    use_container_width=True
                )

                st.image(
                    item["explainability"]["heatmap"],
                    caption="Grad-CAM Heatmap",
                    use_container_width=True
                )

                st.markdown(
                    "### Digital Image Forensic Evidence"
                )

                forensic = item.get(
                    "image_forensics",
                    {}
                )

                for section in [
                    "frequency",
                    "texture",
                    "edges"
                ]:

                    st.write(
                        section.title() + " Analysis"
                    )

                    st.json(
                        forensic.get(section, {})
                    )

                frequency = forensic.get(
                    "frequency",
                    {}
                )

                edges = forensic.get(
                    "edges",
                    {}
                )

                frequency_image = frequency.get(
                    "frequency_visualization"
                )

                edge_image = edges.get(
                    "edge_visualization"
                )

                if frequency_image and Path(
                    frequency_image
                ).exists():

                    st.image(
                        frequency_image,
                        caption="Frequency Spectrum",
                        use_container_width=True
                    )

                if edge_image and Path(
                    edge_image
                ).exists():

                    st.image(
                        edge_image,
                        caption="Edge Detection",
                        use_container_width=True
                    )

            # --------------------------------------------
            # VIDEO EVIDENCE
            # --------------------------------------------

            if modality == "Video":

                st.markdown(
                    "### Video Temporal Evidence"
                )

                st.write(
                    "Frames Analyzed:",
                    item["frames_analyzed"]
                )

                st.write(
                    "Temporal Variation:",
                    item["temporal_variation"]
                )

                st.write(
                    "Fake Frame Ratio:",
                    item["fake_frame_ratio"]
                )

                st.write(
                    "Faces Detected:",
                    item["faces_detected"]
                )

                st.write(
                    "Suspicious Frames"
                )

                if item["suspicious_frames"]:

                    st.dataframe(
                        pd.DataFrame(
                            item["suspicious_frames"]
                        ),
                        use_container_width=True
                    )

                else:

                    st.info(
                        "No frames crossed the prototype "
                        "fake-probability threshold."
                    )

            # --------------------------------------------
            # AUDIO EVIDENCE
            # --------------------------------------------

            if "forensic_features" in item:

                st.markdown(
                    "### Audio Forensic Features"
                )

                st.json(
                    item["forensic_features"]
                )

    # --------------------------------------------------------
    # COMPARISON CHART
    # --------------------------------------------------------

    st.divider()

    st.subheader(
        "Modality Comparison"
    )

    comparison = pd.DataFrame(
        chart_rows
    ).set_index("Modality")

    st.bar_chart(
        comparison[
            ["Fake (%)", "Real (%)"]
        ],
        height=350
    )

    st.dataframe(
        comparison,
        use_container_width=True
    )

    # --------------------------------------------------------
    # FUSION METHOD
    # --------------------------------------------------------

    st.divider()

    st.subheader(
        "Fusion Method"
    )

    st.write(
        "DeepTrust uses equal-weight late fusion. "
        "The combined fake score is calculated as the "
        "arithmetic mean of fake probabilities from "
        "successfully analyzed modalities."
    )

    st.code(
        "Combined Fake Score = "
        "(Image + Video + Audio Fake Scores) / "
        "Number of Successful Modalities"
    )

    st.warning(
        "Image and video use the same image-trained ResNet50 "
        "model. Their predictions may be correlated. The fusion "
        "score is experimental and is not a calibrated "
        "probability or proof of manipulation."
    )

    # --------------------------------------------------------
    # FINAL REPORT DATA
    # --------------------------------------------------------

    report = {

        "project": "DeepTrust",

        "report_type": "Multimodal Forensic Analysis",

        "fusion_method": "Equal-weight late fusion",

        "final_preliminary_classification": final_prediction,

        "combined_fake_score": round(
            combined_fake,
            4
        ),

        "combined_real_score": round(
            combined_real,
            4
        ),

        "modalities_analyzed": list(
            results.keys()
        ),

        "modality_results": results,

        "limitations": [
            "Experimental research prototype.",
            "Scores are not calibrated probabilities.",
            "Grad-CAM shows influential regions, not proof.",
            "Forensic features are indicators, not proof.",
            "Image and video predictions are correlated.",
            "Video analysis uses an image-trained model.",
            "External validation is required.",
            "Generalization to unseen data is not established."
        ]
    }

    safe_report = make_json_safe(
        report
    )

    # --------------------------------------------------------
    # SUCCESSFULLY ANALYZED FILES
    # --------------------------------------------------------

    uploaded_files = {}

    if "Image" in results and image_file:

        uploaded_files["Image"] = (
            image_file.name
        )

    if "Video" in results and video_file:

        uploaded_files["Video"] = (
            video_file.name
        )

    if "Audio" in results and audio_file:

        uploaded_files["Audio"] = (
            audio_file.name
        )

    # --------------------------------------------------------
    # DOWNLOAD REPORTS
    # --------------------------------------------------------

    st.divider()

    st.subheader(
        "Download Forensic Reports"
    )

    # JSON REPORT

    try:

        json_data = json.dumps(
            safe_report,
            indent=4,
            allow_nan=False
        )

        st.download_button(
            label="⬇️ Download JSON Report",
            data=json_data,
            file_name="DeepTrust_Forensic_Report.json",
            mime="application/json"
        )

    except Exception as json_error:

        st.error(
            f"JSON report generation failed: {json_error}"
        )

    # PDF REPORT

    try:

        pdf_data = generate_pdf_report(
            safe_report,
            uploaded_files
        )

        st.download_button(
            label="📄 Download PDF Forensic Report",
            data=pdf_data,
            file_name=(
                "DeepTrust_Forensic_Investigation_Report.pdf"
            ),
            mime="application/pdf",
            type="primary"
        )

        st.success(
            "PDF forensic report generated successfully."
        )

    except Exception as pdf_error:

        st.error(
            f"PDF report generation failed: {pdf_error}"
        )

    # --------------------------------------------------------
    # FINAL DISCLAIMER
    # --------------------------------------------------------

    st.info(
        "These findings are experimental indicators. "
        "They should not be treated as proof of authenticity "
        "or manipulation. Independent forensic validation "
        "is necessary."
    )

    st.success(
        "Multimodal analysis completed successfully."
    )

    # --------------------------------------------------------
    # TEMPORARY FILE CLEANUP
    # --------------------------------------------------------

    for file_path in temporary_files:

        safe_remove(file_path)


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "DeepTrust | Explainable Multimodal Deepfake Detection "
    "and Forensic Analysis | Experimental Research Prototype"
)
