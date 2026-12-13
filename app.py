
import streamlit as st

st.set_page_config(
    page_title="DeepTrust | AI Forensics",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# CUSTOM STYLING

st.markdown("""
<style>
.main {
    background-color: #0b1120;
}
[data-testid="stSidebar"] {
    background-color: #111827;
}
h1, h2, h3 {
    color: #e5e7eb;
}
p, label {
    color: #cbd5e1;
}
div[data-testid="stMetric"] {
    background-color: #172033;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #263449;
}
</style>
""", unsafe_allow_html=True)


# HOME PAGE

st.title("🔬 DeepTrust")

st.subheader(
    "Explainable Multimodal Deepfake Detection & Forensic Analysis"
)

st.markdown("""
An AI-powered research platform for examining digital media authenticity.

Analyze images, videos and audio through machine learning,
forensic feature extraction and explainable AI.
""")

st.divider()


# PLATFORM OVERVIEW

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Media Categories", "3")
    st.caption("Image · Video · Audio")

with col2:
    st.metric("AI Analysis Modules", "Multiple")
    st.caption("Classification and forensic analysis")

with col3:
    st.metric("Explainability", "Grad-CAM")
    st.caption("Visual model interpretation")


# PLATFORM MODULES

st.subheader("Platform Modules")

col1, col2 = st.columns(2)

with col1:
    st.info(
        "**Image Analysis**\n\n"
        "Image classification, Grad-CAM and image forensics."
    )

    st.info(
        "**Audio Analysis**\n\n"
        "Audio classification and audio forensic features."
    )

with col2:
    st.info(
        "**Video Analysis**\n\n"
        "Frame extraction, face detection and temporal analysis."
    )

    st.info(
        "**Multimodal Fusion**\n\n"
        "Combined analysis of image, video and audio results."
    )


st.divider()


# RESEARCH WORKFLOW

st.subheader("Research Workflow")

st.markdown("""
1. Upload digital media.
2. Preprocess the selected media.
3. Run the available trained detection model.
4. Extract forensic features.
5. Generate explainability visualizations.
6. Review results and evaluation evidence.
7. Generate forensic analysis reports.
""")


# PROJECT INFORMATION

st.divider()

st.caption(
    "Research Prototype | DeepTrust | B.Sc. Data Science Honours"
)
