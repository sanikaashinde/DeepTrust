
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    roc_auc_score
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.baseline_cnn import BaselineCNN
from src.image_dataset import DeepfakeImageDataset


def main():

    torch.set_num_threads(4)
    device = torch.device("cpu")

    dataset = DeepfakeImageDataset("test")

    loader = DataLoader(
        dataset,
        batch_size=64,
        shuffle=False,
        num_workers=0
    )

    model = BaselineCNN().to(device)

    model_path = PROJECT_ROOT / "outputs/models/baseline_cnn.pth"
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    actual = []
    predicted = []
    probabilities = []

    with torch.no_grad():

        for images, labels in loader:

            outputs = model(images.to(device))
            probs = torch.softmax(outputs, dim=1)

            actual.extend(labels.tolist())
            predicted.extend(probs.argmax(dim=1).tolist())
            probabilities.extend(probs[:, 1].tolist())

    print("\nACCURACY:", accuracy_score(actual, predicted))
    print("\nCLASSIFICATION REPORT:")
    print(classification_report(
        actual, predicted,
        target_names=["Fake", "Real"]
    ))

    print("CONFUSION MATRIX:")
    print(confusion_matrix(actual, predicted))

    print("ROC-AUC:", roc_auc_score(actual, probabilities))


if __name__ == "__main__":
    main()
