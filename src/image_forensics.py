
import cv2
import numpy as np

class ImageForensics:

    def analyze(self, image_path):

        image = cv2.imread(str(image_path))

        if image is None:
            raise ValueError("Unable to load image")

        gray = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2GRAY
        )

        # Frequency analysis using FFT
        fft = np.fft.fft2(gray)
        fft_shift = np.fft.fftshift(fft)

        magnitude = 20 * np.log(
            np.abs(fft_shift) + 1
        )

        frequency_score = float(
            np.mean(magnitude)
        )

        # Texture analysis
        laplacian = cv2.Laplacian(
            gray,
            cv2.CV_64F
        )

        texture_score = float(
            laplacian.var()
        )

        # Edge density
        edges = cv2.Canny(gray, 100, 200)

        edge_density = float(
            np.mean(edges > 0)
        )

        return {
            "frequency_mean": frequency_score,
            "texture_variance": texture_score,
            "edge_density": edge_density
        }