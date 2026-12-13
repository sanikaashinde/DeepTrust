
import cv2
import numpy as np
from pathlib import Path


class EdgeAnalyzer:
    def analyze(self, image_path, output_path=None):
        image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)

        if image is None:
            raise ValueError("Unable to read image")

        edges = cv2.Canny(
            image,
            threshold1=100,
            threshold2=200
        )

        edge_density = float(
            np.count_nonzero(edges) / edges.size
        )

        if output_path is not None:
            output_path = Path(output_path)
            output_path.parent.mkdir(
                parents=True,
                exist_ok=True
            )
            cv2.imwrite(str(output_path), edges)

        return {
            "edge_density": edge_density,
            "edge_visualization": (
                str(output_path)
                if output_path is not None
                else None
            )
        }
