
import cv2
import numpy as np
from pathlib import Path

from src.image_preprocessor import ImagePreprocessor
from src.gradcam import GradCAM


class ExplanationGenerator:
    def __init__(self, model):
        self.model = model
        self.preprocessor = ImagePreprocessor()

        self.device = next(
            model.parameters()
        ).device

        self.gradcam = GradCAM(
            model=model,
            target_layer=model.features[6],
            device=self.device
        )

    def explain(self, image_path, output_path):
        original = cv2.imread(str(image_path))

        if original is None:
            raise ValueError("Unable to read input image")

        original_rgb = cv2.cvtColor(
            original,
            cv2.COLOR_BGR2RGB
        )

        tensor = self.preprocessor.preprocess(
            image_path
        ).unsqueeze(0)

        heatmap, predicted_class = self.gradcam.generate(
            tensor
        )

        heatmap = np.uint8(255 * heatmap)

        colored_heatmap = cv2.applyColorMap(
            heatmap,
            cv2.COLORMAP_JET
        )

        colored_heatmap = cv2.cvtColor(
            colored_heatmap,
            cv2.COLOR_BGR2RGB
        )

        resized_image = cv2.resize(
            original_rgb,
            (heatmap.shape[1], heatmap.shape[0])
        )

        overlay = cv2.addWeighted(
            resized_image,
            0.55,
            colored_heatmap,
            0.45,
            0
        )

        output_path = Path(output_path)
        output_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        cv2.imwrite(
            str(output_path),
            cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR)
        )

        return {
            "predicted_class": (
                "Fake" if predicted_class == 0 else "Real"
            ),
            "heatmap_path": str(output_path)
        }
