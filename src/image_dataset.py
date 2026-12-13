
import sys
from pathlib import Path

import pandas as pd
from PIL import Image
from torch.utils.data import Dataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.image_preprocessor import ImagePreprocessor


class DeepfakeImageDataset(Dataset):

    def __init__(self, split="train", image_size=224):

        self.data_dir = (
            PROJECT_ROOT / "data/raw/images/real_vs_fake"
        )

        self.csv_path = self.data_dir / f"{split}.csv"
        self.data = pd.read_csv(self.csv_path)

        self.preprocessor = ImagePreprocessor(image_size)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):

        row = self.data.iloc[index]

        image_path = self.data_dir / row["path"]

        image = self.preprocessor.preprocess(image_path)

        label = int(row["label"])

        return image, label
