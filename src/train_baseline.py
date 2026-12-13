
import sys
from pathlib import Path

import torch
import torch.nn as nn
from torch.optim import Adam
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.baseline_cnn import BaselineCNN
from src.image_dataset import DeepfakeImageDataset


def main():

    torch.set_num_threads(4)
    device = torch.device("cpu")

    print("Device:", device)

    full_train = DeepfakeImageDataset("train")
    full_val = DeepfakeImageDataset("valid")

    # Balanced subset: 2000 real + 2000 fake
    labels = full_train.data["label"].to_numpy()

    real_indices = torch.where(torch.tensor(labels == 1))[0]
    fake_indices = torch.where(torch.tensor(labels == 0))[0]

    generator = torch.Generator().manual_seed(42)

    real_indices = real_indices[
        torch.randperm(len(real_indices), generator=generator)[:2000]
    ]

    fake_indices = fake_indices[
        torch.randperm(len(fake_indices), generator=generator)[:2000]
    ]

    train_indices = torch.cat([real_indices, fake_indices]).tolist()

    train_dataset = Subset(full_train, train_indices)

    train_loader = DataLoader(
        train_dataset,
        batch_size=64,
        shuffle=True,
        num_workers=0
    )

    val_loader = DataLoader(
        full_val,
        batch_size=64,
        shuffle=False,
        num_workers=0
    )

    model = BaselineCNN().to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = Adam(model.parameters(), lr=0.001)

    epochs = 2

    for epoch in range(epochs):

        model.train()
        total_loss = 0
        correct = 0
        total = 0

        progress = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}")

        for images, labels in progress:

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

            progress.set_postfix(loss=f"{loss.item():.4f}")

        print(f"Training Loss: {total_loss / len(train_loader):.4f}")
        print(f"Training Accuracy: {100 * correct / total:.2f}%")

        model.eval()
        val_correct = 0
        val_total = 0

        with torch.no_grad():

            for images, labels in tqdm(val_loader, desc="Validation"):

                images = images.to(device)
                labels = labels.to(device)

                outputs = model(images)
                predictions = outputs.argmax(dim=1)

                val_correct += (predictions == labels).sum().item()
                val_total += labels.size(0)

        print(f"Validation Accuracy: {100 * val_correct / val_total:.2f}%")

    output_dir = PROJECT_ROOT / "outputs/models"
    output_dir.mkdir(parents=True, exist_ok=True)

    torch.save(model.state_dict(), output_dir / "baseline_cnn.pth")

    print("BASELINE TRAINING COMPLETED")


if __name__ == "__main__":
    main()
