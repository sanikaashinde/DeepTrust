
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.image_preprocessor import ImagePreprocessor

image_path = PROJECT_ROOT / "data/raw/images/real_vs_fake/train/real"

sample_image = next(image_path.glob("*.jpg"))

preprocessor = ImagePreprocessor(image_size=224)
processed_image = preprocessor.preprocess(sample_image)

print("Image:", sample_image.name)
print("Tensor Shape:", processed_image.shape)
print("Data Type:", processed_image.dtype)
print("Minimum Value:", processed_image.min().item())
print("Maximum Value:", processed_image.max().item())

print("\nIMAGE PREPROCESSING SUCCESSFUL")
