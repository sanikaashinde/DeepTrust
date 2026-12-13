
import cv2
import numpy as np


class TextureAnalyzer:
    def analyze(self, image_path):
        image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)

        if image is None:
            raise ValueError("Unable to read image")

        contrast = float(np.std(image))
        entropy_hist = cv2.calcHist(
            [image],
            [0],
            None,
            [256],
            [0, 256]
        )

        probabilities = entropy_hist.flatten()
        probabilities = probabilities / (
            probabilities.sum() + 1e-10
        )

        entropy = float(
            -np.sum(
                probabilities *
                np.log2(probabilities + 1e-10)
            )
        )

        laplacian_variance = float(
            cv2.Laplacian(
                image,
                cv2.CV_64F
            ).var()
        )

        return {
            "texture_contrast": contrast,
            "image_entropy": entropy,
            "laplacian_variance": laplacian_variance
        }
