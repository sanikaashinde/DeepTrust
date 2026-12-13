
import cv2
import numpy as np
from pathlib import Path


class FrequencyAnalyzer:

    def analyze(self, image_path, output_path=None):

        image = cv2.imread(
            str(image_path),
            cv2.IMREAD_GRAYSCALE
        )

        if image is None:
            raise ValueError("Unable to read image")

        fft = np.fft.fft2(image)
        shifted = np.fft.fftshift(fft)

        magnitude = np.abs(shifted)
        magnitude_spectrum = 20 * np.log1p(magnitude)

        normalized = cv2.normalize(
            magnitude_spectrum,
            None,
            0,
            255,
            cv2.NORM_MINMAX
        ).astype(np.uint8)

        if output_path is not None:

            output_path = Path(output_path)
            output_path.parent.mkdir(
                parents=True,
                exist_ok=True
            )

            cv2.imwrite(
                str(output_path),
                normalized
            )

        return {
            "mean_frequency_magnitude": float(
                np.mean(magnitude)
            ),
            "std_frequency_magnitude": float(
                np.std(magnitude)
            ),
            "frequency_visualization": (
                str(output_path)
                if output_path is not None
                else None
            )
        }
