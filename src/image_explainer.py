
import torch
from pathlib import Path
from PIL import Image

from src.image_preprocessor import ImagePreprocessor
from src.gradcam import GradCAM, create_gradcam_overlay


class ImageExplainer:

    def __init__(self, model):

        self.model = model
        self.preprocessor = ImagePreprocessor(224)
        self.gradcam = GradCAM(model)

    def explain(self, image_path):

        image_tensor = self.preprocessor.preprocess(image_path)
        image_tensor = image_tensor.unsqueeze(0)

        device = next(self.model.parameters()).device
        image_tensor = image_tensor.to(device)

        self.model.eval()

        with torch.no_grad():
            output = self.model(image_tensor)
            probabilities = torch.softmax(output, dim=1)

        predicted_class = probabilities.argmax(dim=1).item()

        confidence = probabilities[0, predicted_class].item()

        heatmap = self.gradcam.generate(
            image_tensor,
            predicted_class
        )

        output_dir = Path("outputs/explanations")
        output_dir.mkdir(parents=True, exist_ok=True)

        overlay_path = output_dir / (
            Path(image_path).stem + "_gradcam.jpg"
        )

        create_gradcam_overlay(
            image_path,
            heatmap,
            overlay_path
        )

        return {
            "prediction": "Real" if predicted_class == 1 else "Fake",
            "confidence": confidence,
            "heatmap": heatmap,
            "overlay_path": str(overlay_path)
        }
