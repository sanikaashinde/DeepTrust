
from pathlib import Path
import tempfile
import json

import streamlit as st
import pandas as pd
import torch
import numpy as np

from src.resnet_model import ResNet50Deepfake
from src.video_analyzer import VideoAnalyzer


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Video Analysis | DeepTrust",
    page_icon="🎬",
    layout="wide"
)

st.title("🎬 Video Deepfake Analysis")

st.caption(
    "Experimental video analysis using frame extraction, "
    "face detection, ResNet50 and temporal analysis."
)

st.warning(
    "This module uses an image-trained ResNet50 model on sampled "
    "video frames. It is an experimental analysis, not a separately "
    "trained or validated video deepfake detector."
)

st.divider()


# --------------------------------------------------
# PROJECT CONFIGURATION
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = (
    ROOT / "outputs" / "models" / "resnet50_deepfake.pth"
)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# --------------------------------------------------
# JSON SAFE CONVERSION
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
# MODEL LOADING
# --------------------------------------------------

@st.cache_resource
def load_model():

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
# VIDEO UPLOAD
# --------------------------------------------------

st.subheader("Upload Video")

uploaded_video = st.file_uploader(
    "Choose a video file",
    type=["mp4", "avi", "mov", "mkv"]
)


if uploaded_video is not None:

    st.video(uploaded_video)

    if st.button(
        "Start Video Analysis",
        type="primary",
        use_container_width=True
    ):

        video_path = None

        try:

            # --------------------------------------
            # SAVE TEMPORARY VIDEO
            # --------------------------------------

            suffix = Path(
                uploaded_video.name
            ).suffix.lower()

            with tempfile.NamedTemporaryFile(
                suffix=suffix,
                delete=False
            ) as temp_video:

                temp_video.write(
                    uploaded_video.getbuffer()
                )

                video_path = Path(
                    temp_video.name
                )

            # --------------------------------------
            # LOAD MODEL
            # --------------------------------------

            with st.spinner("Loading ResNet50 model..."):

                model = load_model()

            # --------------------------------------
            # VIDEO ANALYSIS
            # --------------------------------------

            with st.spinner(
                "Extracting frames, detecting faces "
                "and analyzing video..."
            ):

                analyzer = VideoAnalyzer(model)

                results = analyzer.analyze(video_path)

            if not isinstance(results, dict):
                raise ValueError(
                    "Invalid video analysis result."
                )

            if "summary" not in results:
                raise KeyError(
                    "Video summary not found in analysis results."
                )

            if "frame_predictions" not in results:
                raise KeyError(
                    "Frame predictions not found."
                )

            summary = results["summary"]

            predictions = results["frame_predictions"]

            if not predictions:
                raise ValueError(
                    "No video frames were successfully analyzed."
                )

            # --------------------------------------
            # SUMMARY VALIDATION
            # --------------------------------------

            required_keys = [
                "video_prediction",
                "average_fake_probability",
                "total_frames_analyzed",
                "temporal_variation",
                "fake_frame_ratio"
            ]

            for key in required_keys:

                if key not in summary:
                    raise KeyError(
                        f"Missing video summary field: {key}"
                    )

            prediction = summary["video_prediction"]

            average_fake = float(
                summary["average_fake_probability"]
            )

            temporal_variation = float(
                summary["temporal_variation"]
            )

            fake_frame_ratio = float(
                summary["fake_frame_ratio"]
            )

            total_frames = int(
                summary["total_frames_analyzed"]
            )

            # --------------------------------------
            # VIDEO RESULTS
            # --------------------------------------

            st.success(
                "Video analysis completed."
            )

            st.divider()

            st.subheader("Video Analysis Results")

            col1, col2, col3 = st.columns(3)

            with col1:

                st.metric(
                    "Experimental Classification",
                    prediction
                )

            with col2:

                st.metric(
                    "Average Fake Probability",
                    f"{average_fake * 100:.2f}%"
                )

            with col3:

                st.metric(
                    "Frames Analyzed",
                    total_frames
                )

            if str(prediction).lower() == "fake":

                st.error(
                    "Sampled frames produced an average fake "
                    "probability classified as Fake by the analyzer."
                )

            else:

                st.success(
                    "Sampled frames were classified as Real "
                    "by the analyzer."
                )

            st.caption(
                "The classification is experimental and does not "
                "confirm whether the complete video is authentic."
            )

            # --------------------------------------
            # TEMPORAL ANALYSIS
            # --------------------------------------

            st.divider()

            st.subheader("Temporal Analysis")

            col1, col2 = st.columns(2)

            with col1:

                st.metric(
                    "Temporal Variation",
                    f"{temporal_variation:.4f}"
                )

            with col2:

                st.metric(
                    "Fake Frame Ratio",
                    f"{fake_frame_ratio * 100:.2f}%"
                )

            # --------------------------------------
            # FRAME PREDICTIONS
            # --------------------------------------

            st.divider()

            st.subheader("Frame-wise Predictions")

            dataframe = pd.DataFrame(
                predictions
            )

            required_columns = [
                "frame_number",
                "fake_probability"
            ]

            for column in required_columns:

                if column not in dataframe.columns:
                    raise KeyError(
                        f"Missing frame prediction column: {column}"
                    )

            st.dataframe(
                dataframe,
                use_container_width=True,
                hide_index=True
            )

            # --------------------------------------
            # FRAME PROBABILITY CHART
            # --------------------------------------

            st.subheader(
                "Fake Probability Across Frames"
            )

            chart_data = dataframe[
                ["frame_number", "fake_probability"]
            ].copy()

            chart_data["frame_number"] = pd.to_numeric(
                chart_data["frame_number"],
                errors="coerce"
            )

            chart_data["fake_probability"] = pd.to_numeric(
                chart_data["fake_probability"],
                errors="coerce"
            )

            chart_data = chart_data.dropna()

            if not chart_data.empty:

                chart_data = chart_data.set_index(
                    "frame_number"
                )

                st.line_chart(chart_data)

            else:

                st.info(
                    "Frame probability chart is unavailable."
                )

            # --------------------------------------
            # FACE DETECTION
            # --------------------------------------

            total_faces = sum(
                int(item.get("faces_detected", 0))
                for item in predictions
            )

            st.metric(
                "Total Faces Detected Across Analyzed Frames",
                total_faces
            )

            # --------------------------------------
            # DOWNLOAD REPORT
            # --------------------------------------

            st.divider()

            st.subheader("Download Video Report")

            report = {
                "project": "DeepTrust",
                "analysis_type": (
                    "Experimental frame-based video analysis"
                ),
                "model": "ResNet50 image classifier",
                "video_prediction": prediction,
                "average_fake_probability": average_fake,
                "temporal_variation": temporal_variation,
                "fake_frame_ratio": fake_frame_ratio,
                "total_frames_analyzed": total_frames,
                "total_faces_detected": total_faces,
                "frame_predictions": predictions,
                "device": str(DEVICE),
                "limitation": (
                    "Image-trained model applied to sampled video "
                    "frames. Not a separately trained video detector."
                )
            }

            report = make_json_safe(report)

            report_json = json.dumps(
                report,
                indent=4,
                allow_nan=False
            )

            st.download_button(
                label="Download Video Analysis Report",
                data=report_json,
                file_name="deeptrust_video_report.json",
                mime="application/json"
            )

        except Exception as error:

            st.error(
                "Video analysis failed."
            )

            st.exception(error)

        finally:

            # ----------------------------------
            # TEMPORARY FILE CLEANUP
            # ----------------------------------

            if video_path is not None and video_path.exists():

                video_path.unlink()


else:

    st.info(
        "Upload an MP4, AVI, MOV or MKV video to begin analysis."
    )

    st.markdown("""
    **Video Analysis Pipeline**

    1. Video upload
    2. Frame extraction
    3. Face detection using Haar Cascade
    4. Frame-wise ResNet50 classification
    5. Temporal probability analysis
    6. Video summary
    7. Downloadable forensic report
    """)
