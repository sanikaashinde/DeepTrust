
import streamlit as st
import torch
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    roc_auc_score
)

from src.resnet_model import ResNet50Deepfake


st.set_page_config(
    page_title="Model Evaluation | DeepTrust",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Model Evaluation")
st.write(
    "Evaluate the trained ResNet50 deepfake detection model "
    "using the independent test dataset."
)

ROOT = Path(__file__).resolve().parents[1]
TEST_DIR = ROOT / "data" / "raw" / "images" / "real_vs_fake" / "test"
MODEL_PATH = ROOT / "outputs" / "models" / "resnet50_deepfake.pth"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

st.info(f"Evaluation device: {DEVICE}")


# IMAGE PREPROCESSING

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# LOAD TRAINED MODEL

@st.cache_resource
def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}"
        )

    model = ResNet50Deepfake(num_classes=2)

    try:
        checkpoint = torch.load(
            MODEL_PATH,
            map_location=DEVICE,
            weights_only=False
        )
    except TypeError:
        checkpoint = torch.load(
            MODEL_PATH,
            map_location=DEVICE
        )

    if isinstance(checkpoint, dict):
        if "model_state" in checkpoint:
            state_dict = checkpoint["model_state"]
        elif "model_state_dict" in checkpoint:
            state_dict = checkpoint["model_state_dict"]
        elif "state_dict" in checkpoint:
            state_dict = checkpoint["state_dict"]
        else:
            state_dict = checkpoint
    else:
        state_dict = checkpoint

    if isinstance(state_dict, dict):
        state_dict = {
            key.replace("module.", "", 1): value
            for key, value in state_dict.items()
        }

    model.load_state_dict(state_dict)
    model.to(DEVICE)
    model.eval()

    return model


# MODEL EVALUATION

def evaluate_model():

    if not TEST_DIR.exists():
        raise FileNotFoundError(
            f"Test dataset not found: {TEST_DIR}"
        )

    dataset = datasets.ImageFolder(
        root=str(TEST_DIR),
        transform=transform
    )

    if dataset.classes != ["fake", "real"]:
        raise ValueError(
            f"Unexpected class folders: {dataset.classes}. "
            "Expected fake and real."
        )

    if len(dataset) == 0:
        raise ValueError("Test dataset is empty.")

    dataloader = DataLoader(
        dataset,
        batch_size=16,
        shuffle=False,
        num_workers=0
    )

    model = load_model()

    actual = []
    predicted = []
    fake_probabilities = []

    progress = st.progress(0)
    status = st.empty()

    total_batches = len(dataloader)

    with torch.no_grad():

        for batch_index, (images, labels) in enumerate(dataloader):

            images = images.to(DEVICE)

            outputs = model(images)
            probabilities = torch.softmax(outputs, dim=1)

            predictions = torch.argmax(
                probabilities,
                dim=1
            )

            actual.extend(labels.numpy().tolist())
            predicted.extend(
                predictions.cpu().numpy().tolist()
            )

            # Class 0 = Fake
            fake_probabilities.extend(
                probabilities[:, 0].cpu().numpy().tolist()
            )

            progress.progress(
                (batch_index + 1) / total_batches
            )

            status.text(
                f"Evaluating batch {batch_index + 1} "
                f"of {total_batches}"
            )

    progress.empty()
    status.empty()

    return (
        np.array(actual),
        np.array(predicted),
        np.array(fake_probabilities),
        dataset
    )


# RUN EVALUATION

if st.button("🚀 Run Model Evaluation", type="primary"):

    try:

        with st.spinner("Evaluating ResNet50 on test images..."):

            actual, predicted, fake_probs, dataset = evaluate_model()

        # PERFORMANCE METRICS

        accuracy = accuracy_score(actual, predicted)

        # Macro average: equal importance to Fake and Real
        precision = precision_score(
            actual,
            predicted,
            average="macro",
            zero_division=0
        )

        recall = recall_score(
            actual,
            predicted,
            average="macro",
            zero_division=0
        )

        f1 = f1_score(
            actual,
            predicted,
            average="macro",
            zero_division=0
        )

        # Fake class is treated as positive class
        auc = roc_auc_score(
            (actual == 0).astype(int),
            fake_probs
        )

        st.success("Model evaluation completed!")

        # PERFORMANCE METRICS

        st.subheader("📌 Performance Metrics")

        col1, col2, col3, col4, col5 = st.columns(5)

        col1.metric("Accuracy", f"{accuracy * 100:.2f}%")
        col2.metric("Macro Precision", f"{precision * 100:.2f}%")
        col3.metric("Macro Recall", f"{recall * 100:.2f}%")
        col4.metric("Macro F1-Score", f"{f1 * 100:.2f}%")
        col5.metric("Fake ROC-AUC", f"{auc:.4f}")

        st.caption(
            "Precision, Recall and F1 use macro averaging, "
            "giving equal importance to Fake and Real classes. "
            "ROC-AUC is calculated for the Fake class."
        )

        st.divider()

        # TEST DATASET INFORMATION

        st.subheader("📊 Test Dataset Information")

        c1, c2, c3 = st.columns(3)

        c1.metric("Total Images", len(dataset))

        c2.metric(
            "Fake Images",
            int(np.sum(actual == 0))
        )

        c3.metric(
            "Real Images",
            int(np.sum(actual == 1))
        )

        st.divider()

        # CONFUSION MATRIX

        st.subheader("🔍 Confusion Matrix")

        cm = confusion_matrix(
            actual,
            predicted,
            labels=[0, 1]
        )

        fig, ax = plt.subplots(figsize=(6, 4))

        ax.imshow(cm, interpolation="nearest")

        ax.set_title("ResNet50 Confusion Matrix")
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("Actual Label")

        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])

        ax.set_xticklabels(["Fake", "Real"])
        ax.set_yticklabels(["Fake", "Real"])

        for i in range(2):
            for j in range(2):

                ax.text(
                    j,
                    i,
                    str(cm[i, j]),
                    ha="center",
                    va="center"
                )

        fig.tight_layout()

        st.pyplot(fig)
        plt.close(fig)

        st.caption(
            "Rows represent actual classes and columns represent predicted classes."
        )

        st.divider()

        # ROC CURVE

        st.subheader("📈 ROC Curve")

        fpr, tpr, thresholds = roc_curve(
            actual,
            fake_probs,
            pos_label=0
        )

        fig, ax = plt.subplots(figsize=(7, 4))

        ax.plot(
            fpr,
            tpr,
            label=f"Fake ROC-AUC = {auc:.4f}"
        )

        ax.plot(
            [0, 1],
            [0, 1],
            linestyle="--"
        )

        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.set_title("ROC Curve - Fake Class")

        ax.legend()
        ax.grid(True)

        st.pyplot(fig)
        plt.close(fig)

        st.divider()

        # CLASSIFICATION REPORT

        st.subheader("📋 Classification Report")

        report = classification_report(
            actual,
            predicted,
            labels=[0, 1],
            target_names=["Fake", "Real"],
            output_dict=True,
            zero_division=0
        )

        st.dataframe(
            {
                "Class": ["Fake", "Real"],
                "Precision": [
                    report["Fake"]["precision"],
                    report["Real"]["precision"]
                ],
                "Recall": [
                    report["Fake"]["recall"],
                    report["Real"]["recall"]
                ],
                "F1-Score": [
                    report["Fake"]["f1-score"],
                    report["Real"]["f1-score"]
                ],
                "Support": [
                    report["Fake"]["support"],
                    report["Real"]["support"]
                ]
            },
            use_container_width=True
        )

        st.divider()

        # EVALUATION SUMMARY

        st.subheader("📝 Evaluation Summary")

        st.write("**Model:** ResNet50 Deepfake Detector")
        st.write(f"**Test Images:** {len(dataset)}")
        st.write(f"**Accuracy:** {accuracy * 100:.2f}%")
        st.write(f"**Macro Precision:** {precision * 100:.2f}%")
        st.write(f"**Macro Recall:** {recall * 100:.2f}%")
        st.write(f"**Macro F1-Score:** {f1 * 100:.2f}%")
        st.write(f"**Fake ROC-AUC:** {auc:.4f}")

        st.warning(
            "These metrics measure performance on this test dataset only. "
            "They do not prove that every real or fake image can be "
            "correctly identified. External validation is still required."
        )

    except Exception as error:

        st.error(f"Evaluation failed: {error}")
        st.exception(error)
