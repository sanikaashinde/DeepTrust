
import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly, stft
from pathlib import Path
import torch

class AudioPreprocessor:
    def __init__(self, sample_rate=16000, duration=5, nperseg=512):
        self.sample_rate = sample_rate
        self.duration = duration
        self.nperseg = nperseg

    def load_audio(self, audio_path):
        sample_rate, audio = wavfile.read(str(audio_path))

        if audio.ndim == 2:
            audio = audio.mean(axis=1)

        if np.issubdtype(audio.dtype, np.integer):
            info = np.iinfo(audio.dtype)
            scale = max(abs(info.min), info.max)
            audio = audio.astype(np.float32) / scale
        else:
            audio = audio.astype(np.float32)

        if sample_rate != self.sample_rate:
            from math import gcd
            common = gcd(sample_rate, self.sample_rate)
            audio = resample_poly(
                audio,
                self.sample_rate // common,
                sample_rate // common
            )

        target_length = self.sample_rate * self.duration

        if len(audio) < target_length:
            audio = np.pad(audio, (0, target_length - len(audio)))
        else:
            audio = audio[:target_length]

        return audio

    def preprocess(self, audio_path):
        audio = self.load_audio(audio_path)

        _, _, spectrum = stft(
            audio,
            fs=self.sample_rate,
            nperseg=self.nperseg,
            noverlap=256
        )

        magnitude = np.abs(spectrum)
        log_spectrogram = np.log1p(magnitude)

        return torch.tensor(
            log_spectrogram,
            dtype=torch.float32
        ).unsqueeze(0)
