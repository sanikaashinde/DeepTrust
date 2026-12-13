
import sys
from pathlib import Path

import torch
import torch.nn as nn
from torch.optim import Adam
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.resnet_model import ResNet50Deepfake
from src.image_dataset import DeepfakeImageDataset


def main():

    torch.set_num_threads(4)
    device = torch.device("cpu")

    print("Device:", device)

    full_train = DeepfakeImageDataset("train")
    full_val = DeepfakeImageDataset("valid")

    labels = full_train.data["label"].to_numpy()

    real_idx = torch.where(torch.tensor(labels == 1))[0]
    fake_idx = torch.where(torch.tensor(labels == 0))[0]

    generator = torch.Generator().manual_seed(42)

    real_idx = real_idx[
        torch.randperm(len(real_idx), generator=generator)[:2000]
    ]

    fake_idx = fake_idx[
        torch.randperm(len(fake_idx), generator=generator)[:2000]
    ]

    train_indices = torch.cat([real_idx, fake_idx]).tolist()

    train_dataset = Subset(full_train, train_indices)

    val_labels = full_val.data["label"].to_numpy()

    val_real = torch.where(torch.tensor(val_labels == 1))[0][:500]
    val_fake = torch.where(torch.tensor(val_labels == 0))[0][:500]

    val_indices = torch.cat([val_real, val_fake]).tolist()
    val_dataset = Subset(full_val, val_indices)

    train_loader = DataLoader(
        train_dataset,
        batch_size=32,
        shuffle=True,
        num_workers=0
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=32,
        shuffle=False,
        num_workers=0
    )

    model = ResNet50Deepfake().to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = Adam(model.model.fc.parameters(), lr=0.001)

    epochs = 3

    for epoch in range(epochs):

        model.train()

        total_loss = 0
        correct = 0
        total = 0

        for images, labels in tqdm(
            train_loader,
            desc=f"Epoch {epoch+1}/{epochs}"
        ):

            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            outputs = model(images)
            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            predictions = outputs.argmax(dim=1)

            correct += (predictions == labels).sum().item()
            total += labels.size(0)

        print(f"\nEpoch {epoch+1}")
        print(f"Loss: {total_loss / len(train_loader):.4f}")
        print(f"Train Accuracy: {100 * correct / total:.2f}%")

        model.eval()

        val_correct = 0
        val_total = 0

        with torch.no_grad():

            for images, labels in val_loader:

                outputs = model(images.to(device))
                predictions = outputs.argmax(dim=1)

                val_correct += (predictions == labels).sum().item()
                val_total += labels.size(0)

        print(f"Validation Accuracy: {100 * val_correct / val_total:.2f}%")

    output_dir = PROJECT_ROOT / "outputs/models"
    output_dir.mkdir(parents=True, exist_ok=True)

    torch.save(
        model.state_dict(),
        output_dir / "resnet50_deepfake.pth"
    )

    print("\nRESNET50 TRAINING COMPLETED")


if __name__ == "__main__":
    main()
