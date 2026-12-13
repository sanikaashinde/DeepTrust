
from pathlib import Path
from datetime import datetime
import json
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
REPORT_DIR = ROOT / "outputs/reports"
RESULT_DIR = ROOT / "outputs/results"

def generate_report():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    report = {
        "project": "DeepTrust",
        "generated_at": datetime.now().isoformat(),
        "title": "Explainable Multimodal Deepfake Detection and Forensic Analysis",
        "evaluation_results": {},
        "available_models": [],
        "limitations": [
            "Results depend on dataset coverage.",
            "Frame-level evaluation does not establish video-level accuracy.",
            "Audio and cross-modal predictions require independent validation."
        ]
    }

    model_dir = ROOT / "outputs/models"
    if model_dir.exists():
        report["available_models"] = [
            p.name for p in model_dir.glob("*.pth")
        ]

    metrics_file = RESULT_DIR / "model_comparison.csv"
    if metrics_file.exists():
        report["evaluation_results"]["models"] = (
            pd.read_csv(metrics_file).to_dict(orient="records")
        )

    output = REPORT_DIR / "deeptrust_final_report.json"
    with open(output, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=4, ensure_ascii=False)

    return output

if __name__ == "__main__":
    print("Report created:", generate_report())