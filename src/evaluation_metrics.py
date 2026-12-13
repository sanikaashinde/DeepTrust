
import numpy as np

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

class EvaluationMetrics:
    def calculate(self, y_true, y_pred, y_prob):
        y_true = np.asarray(y_true)
        y_pred = np.asarray(y_pred)
        y_prob = np.asarray(y_prob)

        return {
            "accuracy": float(
                accuracy_score(y_true, y_pred)
            ),
            "precision": float(
                precision_score(
                    y_true, y_pred,
                    zero_division=0
                )
            ),
            "recall": float(
                recall_score(
                    y_true, y_pred,
                    zero_division=0
                )
            ),
            "f1_score": float(
                f1_score(
                    y_true, y_pred,
                    zero_division=0
                )
            ),
            "roc_auc": float(
                roc_auc_score(y_true, y_prob)
            ),
            "confusion_matrix": confusion_matrix(
                y_true, y_pred
            ).tolist(),
            "classification_report": classification_report(
                y_true,
                y_pred,
                target_names=["Fake", "Real"],
                output_dict=True,
                zero_division=0
            )
        }