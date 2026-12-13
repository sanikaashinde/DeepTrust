
import matplotlib.pyplot as plt
import numpy as np
from src.audio_preprocessor import AudioPreprocessor


class AudioVisualizer:
    def __init__(self):
        self.preprocessor = AudioPreprocessor()

    def create_spectrogram(self, audio_path, output_path):
        audio = self.preprocessor.load_audio(audio_path)

        plt.figure(figsize=(12, 5))
        plt.specgram(
            audio,
            NFFT=512,
            Fs=self.preprocessor.sample_rate,
            noverlap=256,
            cmap="magma"
        )

        plt.title("Audio Spectrogram")
        plt.xlabel("Time (seconds)")
        plt.ylabel("Frequency (Hz)")
        plt.colorbar(label="Intensity")
        plt.tight_layout()

        plt.savefig(output_path, dpi=150)
        plt.close()

        return str(output_path)

    def create_waveform(self, audio_path, output_path):
        audio = self.preprocessor.load_audio(audio_path)

        time_axis = np.arange(len(audio)) / self.preprocessor.sample_rate

        plt.figure(figsize=(12, 4))
        plt.plot(time_axis, audio, linewidth=0.5)
        plt.title("Audio Waveform")
        plt.xlabel("Time (seconds)")
        plt.ylabel("Amplitude")
        plt.tight_layout()

        plt.savefig(output_path, dpi=150)
        plt.close()

        return str(output_path)
