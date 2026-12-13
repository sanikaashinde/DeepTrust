
import pandas as pd
from pathlib import Path
from torch.utils.data import Dataset
from src.audio_preprocessor import AudioPreprocessor

PROJECT_ROOT = Path(__file__).resolve().parent.parent

class DeepfakeAudioDataset(Dataset):
    def __init__(self, csv_path, audio_root, duration=5):
        self.data = pd.read_csv(csv_path)
        self.audio_root = Path(audio_root)
        self.preprocessor = AudioPreprocessor(duration=duration)

        required_columns = {"path", "label"}
        if not required_columns.issubset(self.data.columns):
            raise ValueError("CSV must contain path and label columns")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        row = self.data.iloc[index]
        audio_path = self.audio_root / str(row["path"])

        features = self.preprocessor.preprocess(audio_path)
        label = int(row["label"])

        return features, label
