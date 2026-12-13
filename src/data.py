from pathlib import Path
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from config.settings import IMAGE_SIZE, SEED
import torch

def get_transforms(train=False):
    if train:
        return transforms.Compose([
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.08, contrast=0.08, saturation=0.05),
            transforms.ToTensor(),
            transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
        ])
    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)), transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
    ])

def make_loader(root, split, batch_size=8, train=False, workers=0):
    folder = Path(root) / split
    if not folder.exists():
        raise FileNotFoundError(f"Split folder missing: {folder}")
    ds = datasets.ImageFolder(folder, transform=get_transforms(train))
    if ds.classes != ["fake", "real"]:
        # ImageFolder sorts folder names; class index is recorded, don't assume labels.
        print("Detected class folders:", ds.classes)
    generator = torch.Generator().manual_seed(SEED)
    return DataLoader(ds, batch_size=batch_size, shuffle=train, num_workers=workers,
                     pin_memory=torch.cuda.is_available(), generator=generator), ds
