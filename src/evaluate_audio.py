
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from src.audio_dataset import AudioDataset
from src.audio_model import AudioCNN

ROOT = Path(__file__).resolve().parent.parent
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def main():
    model_path = ROOT / "outputs/models/audio_cnn.pth"
    test_csv = ROOT / "data/processed/audio/test.csv"

    if not model_path.exists() or not test_csv.exists():
        print("Audio model or test dataset missing.")
        return

    dataset = AudioDataset(str(test_csv))
    loader = DataLoader(dataset, batch_size=16, shuffle=False)

    model = AudioCNN().to(DEVICE)
    model.load_state_dict(torch.load(model_path, map_location=DEVICE, weights_only=True))
    model.eval()

    actual, predicted = [], []

    with torch.no_grad():
        for x, y in loader:
            output = model(x.to(DEVICE))
            predicted.extend(output.argmax(1).cpu().tolist())
            actual.extend(y.tolist())

    print("Accuracy:", accuracy_score(actual, predicted))
    print(classification_report(actual, predicted, target_names=["Fake", "Real"]))
    print("Confusion Matrix:\n", confusion_matrix(actual, predicted))

if __name__ == "__main__":
    main()
