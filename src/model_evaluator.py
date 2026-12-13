
import torch
import torch.nn.functional as F
import numpy as np

from src.evaluation_metrics import EvaluationMetrics

class ModelEvaluator:
    def __init__(self, model, device="cpu"):
        self.model = model
        self.device = device
        self.metrics = EvaluationMetrics()

    def evaluate(self, dataloader):
        self.model.to(self.device)
        self.model.eval()

        actual_labels = []
        predicted_labels = []
        probabilities = []

        with torch.no_grad():
            for images, labels in dataloader:
                images = images.to(self.device)

                outputs = self.model(images)
                probs = F.softmax(outputs, dim=1)

                predictions = torch.argmax(
                    probs,
                    dim=1
                )

                actual_labels.extend(
                    labels.numpy().tolist()
                )

                predicted_labels.extend(
                    predictions.cpu().numpy().tolist()
                )

                probabilities.extend(
                    probs[:, 1].cpu().numpy().tolist()
                )

        results = self.metrics.calculate(
            actual_labels,
            predicted_labels,
            probabilities
        )

        return results