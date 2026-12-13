
from pathlib import Path
import sys
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.baseline_cnn import BaselineCNN

model = BaselineCNN()

dummy_input = torch.randn(2, 3, 224, 224)

output = model(dummy_input)

print("Input Shape:", dummy_input.shape)
print("Output Shape:", output.shape)
print("Model Parameters:", sum(p.numel() for p in model.parameters()))

print("\nBASELINE CNN MODEL WORKING")
