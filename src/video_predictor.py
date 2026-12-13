
import torch
from pathlib import Path

from src.image_preprocessor import ImagePreprocessor


class VideoPredictor:

    def __init__(self, model):

        self.model = model
        self.preprocessor = ImagePreprocessor(224)

    def predict_frame(self, frame_path):

        image = self.preprocessor.preprocess(frame_path)

        device = next(self.model.parameters()).device

        image = image.unsqueeze(0).to(device)

        self.model.eval()

        with torch.no_grad():

            output = self.model(image)

            probabilities = torch.softmax(output, dim=1)

        predicted_class = probabilities.argmax(dim=1).item()

        return {
            "prediction": "Real" if predicted_class == 1 else "Fake",
            "fake_probability": float(probabilities[0, 0]),
            "real_probability": float(probabilities[0, 1])
        }
