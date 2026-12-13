
import sys
from pathlib import Path

import torch
import numpy as np
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader, Subset
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    roc_auc_score,
    roc_curve
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.resnet_model import ResNet50Deepfake
from src.image_dataset import DeepfakeImageDataset


def main():

    torch.set_num_threads(4)
    device = torch.device("cpu")

    print("Loading test dataset...")

    dataset = DeepfakeImageDataset("test")

    # Balanced subset for faster evaluation
    labels = dataset.data["label"].to_numpy()

    fake_indices = np.where(labels == 0)[0][:1000]
    real_indices = np.where(labels == 1)[0][:1000]

    indices = np.concatenate([fake_indices, real_indices])

    test_dataset = Subset(dataset, indices)

    loader = DataLoader(
        test_dataset,
        batch_size=32,
        shuffle=False,
        num_workers=0
    )

    model = ResNet50Deepfake().to(device)

    model_path = PROJECT_ROOT / "outputs/models/resnet50_deepfake.pth"

    model.load_state_dict(
        torch.load(model_path, map_location=device)
    )

    model.eval()

    actual = []
    predicted = []
    probabilities = []

    print("Evaluating ResNet50...")

    with torch.no_grad():

        for images, labels in loader:

            outputs = model(images.to(device))

            probs = torch.softmax(outputs, dim=1)

            predictions = probs.argmax(dim=1)

            actual.extend(labels.numpy())
            predicted.extend(predictions.numpy())
            probabilities.extend(probs[:, 1].numpy())

    actual = np.array(actual)
    predicted = np.array(predicted)
    probabilities = np.array(probabilities)

    accuracy = accuracy_score(actual, predicted)
    auc = roc_auc_score(actual, probabilities)

    print("\n========== RESNET50 RESULTS ==========")
    print("Accuracy:", round(accuracy, 4))
    print("ROC-AUC:", round(auc, 4))

    print("\nClassification Report:")
    print(classification_report(
        actual,
        predicted,
        target_names=["Fake", "Real"]
    ))

    cm = confusion_matrix(actual, predicted)

    print("Confusion Matrix:")
    print(cm)

    output_dir = PROJECT_ROOT / "outputs/results"
    graph_dir = PROJECT_ROOT / "outputs/graphs"

    output_dir.mkdir(parents=True, exist_ok=True)
    graph_dir.mkdir(parents=True, exist_ok=True)

    # Save results
    np.save(output_dir / "resnet_actual.npy", actual)
    np.save(output_dir / "resnet_predicted.npy", predicted)
    np.save(output_dir / "resnet_probabilities.npy", probabilities)

    # Confusion Matrix
    plt.figure(figsize=(6, 5))
    plt.imshow(cm)
    plt.title("ResNet50 Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.xticks([0, 1], ["Fake", "Real"])
    plt.yticks([0, 1], ["Fake", "Real"])

    for i in range(2):
        for j in range(2):
            plt.text(j, i, cm[i, j], ha="center", va="center")

    plt.tight_layout()
    plt.savefig(graph_dir / "resnet_confusion_matrix.png")
    plt.close()

    # ROC Curve
    fpr, tpr, _ = roc_curve(actual, probabilities)

    plt.figure(figsize=(7, 5))
    plt.plot(fpr, tpr, label=f"ResNet50 AUC = {auc:.3f}")
    plt.plot([0, 1], [0, 1], linestyle="--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ResNet50 ROC Curve")
    plt.legend()
    plt.tight_layout()

    plt.savefig(graph_dir / "resnet_roc_curve.png")
    plt.close()

    # Accuracy graph
    plt.figure(figsize=(5, 4))
    plt.bar(["ResNet50"], [accuracy])
    plt.ylim(0, 1)
    plt.title("ResNet50 Test Accuracy")
    plt.ylabel("Accuracy")

    plt.tight_layout()
    plt.savefig(graph_dir / "resnet_accuracy.png")
    plt.close()

    print("\nGraphs saved:")
    print("outputs/graphs/resnet_confusion_matrix.png")
    print("outputs/graphs/resnet_roc_curve.png")
    print("outputs/graphs/resnet_accuracy.png")

    print("\nRESNET EVALUATION COMPLETE")


if __name__ == "__main__":
    main()
