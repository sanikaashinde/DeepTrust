from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
IMAGE_SIZE = 224
NUM_CLASSES = 2
CLASS_NAMES = ["real", "fake"]
DATA_DIR = ROOT / "data" / "raw" / "images"
MODEL_DIR = ROOT / "outputs" / "models"
REPORT_DIR = ROOT / "outputs" / "reports"
PLOT_DIR = ROOT / "outputs" / "plots"
SEED = 42
