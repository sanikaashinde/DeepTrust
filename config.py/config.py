
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

IMAGE_DATASET_DIR = RAW_DATA_DIR / "images" / "real_vs_fake"

OUTPUTS_DIR = PROJECT_ROOT / "outputs"
MODEL_DIR = OUTPUTS_DIR / "models"
RESULTS_DIR = OUTPUTS_DIR / "results"
EDA_DIR = OUTPUTS_DIR / "eda"
REPORTS_DIR = OUTPUTS_DIR / "reports"

IMAGE_SIZE = 224
NUM_CLASSES = 2

CLASS_NAMES = {
    0: "Fake",
    1: "Real"
}

DEVICE = "cuda" if __import__("torch").cuda.is_available() else "cpu"

for directory in [
    PROCESSED_DATA_DIR,
    MODEL_DIR,
    RESULTS_DIR,
    EDA_DIR,
    REPORTS_DIR
]:
    directory.mkdir(parents=True, exist_ok=True)