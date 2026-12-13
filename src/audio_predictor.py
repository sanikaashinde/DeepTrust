
import torch
import torch.nn.functional as F
from pathlib import Path

from src.audio_model import AudioDeepfakeCNN
from src.audio_preprocessor import AudioPreprocessor


class AudioPredictor:
    def __init__(self, model_path="outputs/models/audio_cnn.pth"):
        self.device = torch.device("cpu")
        self.preprocessor = AudioPreprocessor()
        self.model = AudioDeepfakeCNN().to(self.device)

        self.model_path = Path(model_path)
        self.model_loaded = False

        if self.model_path.exists():
            checkpoint = torch.load(
                self.model_path,
                map_location=self.device,
                weights_only=True
            )
            self.model.load_state_dict(checkpoint)
            self.model.eval()
            self.model_loaded = True

    def predict(self, audio_path):
        if not self.model_loaded:
            raise RuntimeError(
                "Audio model is not trained yet. "
                "Train the model before prediction."
            )

        features = self.preprocessor.preprocess(audio_path)
        features = features.unsqueeze(0).to(self.device)

        with torch.no_grad():
            outputs = self.model(features)
            probabilities = F.softmax(outputs, dim=1)[0]

        fake_probability = float(probabilities[0])
        real_probability = float(probabilities[1])

        return {
            "prediction": "Fake" if fake_probability >= real_probability else "Real",
            "fake_probability": fake_probability,
            "real_probability": real_probability
        }
