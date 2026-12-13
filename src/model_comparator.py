
import pandas as pd
from pathlib import Path

class ModelComparator:
    def __init__(self):
        self.results = []

    def add_result(self, model_name, metrics):
        self.results.append({
            "Model": model_name,
            "Accuracy": metrics["accuracy"],
            "Precision": metrics["precision"],
            "Recall": metrics["recall"],
            "F1 Score": metrics["f1_score"],
            "ROC AUC": metrics["roc_auc"]
        })

    def get_comparison(self):
        if not self.results:
            raise ValueError("No model results available")

        return pd.DataFrame(self.results)

    def save_comparison(self, output_path):
        output_path = Path(output_path)
        output_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        comparison = self.get_comparison()
        comparison.to_csv(
            output_path,
            index=False
        )

        return str(output_path)