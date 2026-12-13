
from pathlib import Path
import torch
import torch.nn as nn
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from src.video_predictor import VideoPredictor

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data/processed/video"
MODEL_DIR = ROOT / "outputs/models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

class VideoFrameDataset(Dataset):
    def __init__(self, csv_path):
        self.df = pd.read_csv(csv_path)
        self.transform = transforms.Compose([
            transforms.Resize((224,224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
        ])

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):
        row = self.df.iloc[index]
        image = Image.open(ROOT / row["path"]).convert("RGB")
        return self.transform(image), int(row["label"])

def main():
    train_csv = DATA_DIR / "train.csv"
    valid_csv = DATA_DIR / "valid.csv"

    if not train_csv.exists() or not valid_csv.exists():
        print("Video frame datasets missing. Training skipped.")
        return

    from src.resnet_model import ResNet50Deepfake

    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_loader = DataLoader(VideoFrameDataset(train_csv), batch_size=16, shuffle=True)
    valid_loader = DataLoader(VideoFrameDataset(valid_csv), batch_size=16)

    model = ResNet50Deepfake().to(device)
    for p in model.parameters():
        p.requires_grad = True

    optimizer = torch.optim.Adam(model.parameters(), lr=0.00001)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(2):
        model.train()
        for x,y in train_loader:
            x,y = x.to(device),y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x),y)
            loss.backward()
            optimizer.step()

        model.eval()
        correct,total = 0,0
        with torch.no_grad():
            for x,y in valid_loader:
                x,y=x.to(device),y.to(device)
                correct += (model(x).argmax(1)==y).sum().item()
                total += y.size(0)

        print(f"Epoch {epoch+1} | Validation accuracy: {correct/max(total,1):.4f}")

    torch.save(model.state_dict(), MODEL_DIR / "video_resnet.pth")
    print("Video model saved.")

if __name__ == "__main__":
    main()