
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.image_dataloader import create_dataloader

loader = create_dataloader(
    split="train",
    batch_size=32
)

images, labels = next(iter(loader))

print("Total Batches:", len(loader))
print("Batch Image Shape:", images.shape)
print("Batch Labels Shape:", labels.shape)
print("Real Images:", (labels == 1).sum().item())
print("Fake Images:", (labels == 0).sum().item())

print("\nDATALOADER WORKING SUCCESSFULLY")
