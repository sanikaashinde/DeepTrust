
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, classification_report
from src.train_video import VideoFrameDataset
from src.resnet_model import ResNet50Deepfake

ROOT = Path(__file__).resolve().parent.parent

def main():
    csv_path = ROOT / "data/processed/video/test.csv"
    model_path = ROOT / "outputs/models/video_resnet.pth"

    if not csv_path.exists() or not model_path.exists():
        print("Video test dataset or trained model missing.")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loader = DataLoader(VideoFrameDataset(csv_path), batch_size=16)

    model = ResNet50Deepfake().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.eval()

    actual,predicted=[],[]
    with torch.no_grad():
        for x,y in loader:
            output=model(x.to(device))
            predicted.extend(output.argmax(1).cpu().tolist())
            actual.extend(y.tolist())

    print("Accuracy:",accuracy_score(actual,predicted))
    print(classification_report(actual,predicted,target_names=["Fake","Real"]))

if __name__ == "__main__":
    main()