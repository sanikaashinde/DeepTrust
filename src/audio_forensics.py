
import numpy as np
from scipy.signal import stft
from src.audio_preprocessor import AudioPreprocessor

class AudioForensics:
    def __init__(self):
        self.preprocessor = AudioPreprocessor()

    def analyze(self, audio_path):
        audio = self.preprocessor.load_audio(audio_path)

        rms_energy = float(
            np.sqrt(np.mean(audio ** 2))
        )

        zero_crossings = float(
            np.mean(np.abs(np.diff(np.sign(audio))) / 2)
        )

        frequencies, _, spectrum = stft(
            audio,
            fs=self.preprocessor.sample_rate,
            nperseg=512
        )

        magnitude = np.abs(spectrum)
        mean_spectrum = np.mean(magnitude, axis=1)

        total_energy = np.sum(mean_spectrum) + 1e-10

        spectral_centroid = float(
            np.sum(frequencies * mean_spectrum) / total_energy
        )

        cumulative_energy = np.cumsum(mean_spectrum)
        rolloff_index = np.searchsorted(
            cumulative_energy,
            0.85 * total_energy
        )

        spectral_rolloff = float(
            frequencies[min(rolloff_index, len(frequencies) - 1)]
        )

        return {
            "duration_seconds": len(audio) / self.preprocessor.sample_rate,
            "rms_energy": rms_energy,
            "zero_crossing_rate": zero_crossings,
            "spectral_centroid": spectral_centroid,
            "spectral_rolloff": spectral_rolloff
        }