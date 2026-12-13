
from torch.utils.data import DataLoader
from src.image_dataset import DeepfakeImageDataset


def create_dataloader(
    split="train",
    batch_size=32,
    shuffle=None
):
    dataset = DeepfakeImageDataset(split=split)

    if shuffle is None:
        shuffle = split == "train"

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        pin_memory=False
    )

    return loader
