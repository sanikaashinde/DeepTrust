
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.image_dataset import DeepfakeImageDataset

dataset = DeepfakeImageDataset(split="train")

image, label = dataset[0]

print("Dataset Size:", len(dataset))
print("Image Shape:", image.shape)
print("Label:", label)
print("Dataset Loader Working Successfully")
