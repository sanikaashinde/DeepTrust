
import streamlit as st
import joblib
import tempfile
import json
import numpy as np

from pathlib import Path

from src.audio_detector import extract_audio_features


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="DeepTrust | Audio Analysis",
    page_icon="🎧",
    layout="wide"
)

ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = (
    ROOT / "outputs" / "models" / "audio_deepfake_model.pkl"
)

st.title("🎧 DeepTrust - Audio Deepfake Detection")

st.caption(
    "AI-Based Audio Forensic Analysis System"
)

st.divider()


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
# AUDIO MODEL LOADING
# --------------------------------------------------

@st.cache_resource
def load_audio_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Audio model not found: {MODEL_PATH}"
        )

    model = joblib.load(MODEL_PATH)

    if not hasattr(model, "predict_proba"):
        raise ValueError(
            "Loaded audio model does not support predict_proba."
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


# --------------------------------------------------
# AUDIO UPLOAD
# --------------------------------------------------

st.subheader("Upload Audio File")

uploaded_file = st.file_uploader(
    "Choose an audio file",
    type=["wav", "flac", "ogg"]
)


if uploaded_file is not None:

    st.audio(uploaded_file)

    if st.button(
        "Analyze Audio",
        type="primary",
        use_container_width=True
    ):

        temp_path = None

        try:

            # --------------------------------------
            # MODEL CHECK
            # --------------------------------------

            if not MODEL_PATH.exists():

                st.error(
                    "Audio model not found. "
                    "Train the audio model first."
                )

                st.stop()

            # --------------------------------------
            # SAVE TEMPORARY AUDIO
            # --------------------------------------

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

                temp_path = Path(temp.name)

            # --------------------------------------
            # FEATURE EXTRACTION AND PREDICTION
            # --------------------------------------

            with st.spinner(
                "Extracting audio features and analyzing..."
            ):

                features, report = extract_audio_features(
                    temp_path
                )

                features = np.asarray(
                    features,
                    dtype=np.float32
                )

                if features.ndim != 1:
                    raise ValueError(
                        "Unexpected audio feature dimensions."
                    )

                if len(features) != 42:
                    raise ValueError(
                        f"Expected 42 audio features, "
                        f"but received {len(features)}."
                    )

                if not np.all(np.isfinite(features)):
                    raise ValueError(
                        "Audio features contain invalid values."
                    )

                model = load_audio_model()

                probabilities = model.predict_proba(
                    features.reshape(1, -1)
                )[0]

                classes = list(model.classes_)

                fake_probability = float(
                    probabilities[classes.index(0)]
                )

                real_probability = float(
                    probabilities[classes.index(1)]
                )

                prediction = (
                    "REAL"
                    if real_probability >= fake_probability
                    else "FAKE"
                )

                confidence = max(
                    real_probability,
                    fake_probability
                ) * 100

            # --------------------------------------
            # DETECTION RESULTS
            # --------------------------------------

            st.success(
                "Audio analysis completed successfully."
            )

            st.divider()

            st.subheader("Audio Detection Results")

            col1, col2, col3 = st.columns(3)

            with col1:

                if prediction == "REAL":
                    st.success("REAL AUDIO")
                else:
                    st.error("FAKE AUDIO")

            with col2:

                st.metric(
                    "Prediction Confidence",
                    f"{confidence:.2f}%"
                )

            with col3:

                st.metric(
                    "Model",
                    "Random Forest"
                )

            # --------------------------------------
            # CLASS PROBABILITIES
            # --------------------------------------

            st.divider()

            st.subheader("Class Probabilities")

            col1, col2 = st.columns(2)

            with col1:

                st.metric(
                    "Real Probability",
                    f"{real_probability * 100:.2f}%"
                )

            with col2:

                st.metric(
                    "Fake Probability",
                    f"{fake_probability * 100:.2f}%"
                )

            probability_chart = {
                "Real": real_probability,
                "Fake": fake_probability
            }

            st.bar_chart(probability_chart)

            # --------------------------------------
            # AUDIO FORENSIC ANALYSIS
            # --------------------------------------

            st.divider()

            st.subheader("Audio Forensic Analysis")

            safe_report = make_json_safe(report)

            if isinstance(safe_report, dict):

                col1, col2 = st.columns(2)

                items = list(safe_report.items())

                for i, (key, value) in enumerate(items):

                    with (col1 if i % 2 == 0 else col2):

                        if isinstance(value, (int, float)):
                            display_value = f"{value:.4f}" if isinstance(value, float) else str(value)
                        else:
                            display_value = str(value)

                        st.metric(
                            key.replace("_", " ").title(),
                            display_value
                        )

            else:

                st.json(safe_report)

            # --------------------------------------
            # ANALYSIS SUMMARY
            # --------------------------------------

            st.divider()

            st.subheader("Analysis Summary")

            result = {
                "project": "DeepTrust",
                "analysis_type": "Audio Deepfake Detection",
                "model": "Random Forest",
                "prediction": prediction,
                "confidence_percent": round(
                    confidence, 2
                ),
                "real_probability_percent": round(
                    real_probability * 100, 2
                ),
                "fake_probability_percent": round(
                    fake_probability * 100, 2
                ),
                "features_extracted": len(features),
                "forensic_analysis": safe_report
            }

            result = make_json_safe(result)

            st.json(result)

            # --------------------------------------
            # DOWNLOAD JSON REPORT
            # --------------------------------------

            report_json = json.dumps(
                result,
                indent=4,
                allow_nan=False
            )

            st.download_button(
                label="Download Audio Analysis Report",
                data=report_json,
                file_name="deeptrust_audio_report.json",
                mime="application/json"
            )

            # --------------------------------------
            # DISCLAIMER
            # --------------------------------------

            st.info(
                "This is an experimental machine-learning baseline. "
                "Prediction confidence is not a verified probability "
                "of authenticity. Results depend on training dataset "
                "quality and may not generalize to unseen speakers "
                "or recording conditions."
            )

        except Exception as error:

            st.error(
                "Audio analysis failed."
            )

            st.exception(error)

        finally:

            # ----------------------------------
            # TEMPORARY FILE CLEANUP
            # ----------------------------------

            if temp_path is not None and temp_path.exists():

                temp_path.unlink()


else:

    st.info(
        "Upload a WAV, FLAC or OGG audio file to begin analysis."
    )

    st.markdown("""
    **Audio Analysis Pipeline**

    1. Audio upload
    2. Audio preprocessing
    3. Extraction of 42 audio features
    4. Random Forest classification
    5. Fake/Real probability calculation
    6. Audio forensic analysis
    7. Downloadable JSON report
    """)
