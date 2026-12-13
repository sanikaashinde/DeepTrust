
import matplotlib.pyplot as plt
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay
)
from pathlib import Path

class EvaluationVisualizer:
    def __init__(self):
        pass

    def plot_confusion_matrix(
        self,
        y_true,
        y_pred,
        output_path
    ):
        output_path = Path(output_path)
        output_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        fig, ax = plt.subplots(figsize=(6, 5))

        ConfusionMatrixDisplay.from_predictions(
            y_true,
            y_pred,
            display_labels=["Fake", "Real"],
            cmap="Blues",
            ax=ax
        )

        ax.set_title("Confusion Matrix")
        fig.tight_layout()
        fig.savefig(output_path, dpi=150)
        plt.close(fig)

        return str(output_path)

    def plot_roc_curve(
        self,
        y_true,
        y_prob,
        output_path
    ):
        output_path = Path(output_path)
        output_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        fig, ax = plt.subplots(figsize=(6, 5))

        RocCurveDisplay.from_predictions(
            y_true,
            y_prob,
            ax=ax
        )

        ax.set_title("ROC Curve")
        fig.tight_layout()
        fig.savefig(output_path, dpi=150)
        plt.close(fig)

        return str(output_path)