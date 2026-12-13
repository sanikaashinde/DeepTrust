
import numpy as np
import soundfile as sf
from scipy.signal import stft, resample_poly
from scipy.fft import dct
from math import gcd


def extract_audio_features(file_path):
    audio, sr = sf.read(file_path, dtype="float32")

    if audio.ndim == 2:
        audio = np.mean(audio, axis=1)

    if len(audio) == 0:
        raise ValueError("Empty audio file.")

    if sr != 16000:
        common = gcd(sr, 16000)
        audio = resample_poly(
            audio, 16000 // common, sr // common
        )
        sr = 16000

    audio = np.nan_to_num(audio)
    audio = audio / (np.max(np.abs(audio)) + 1e-8)

    duration = len(audio) / sr

    if duration < 0.25:
        raise ValueError("Audio must be at least 0.25 seconds long.")

    frequencies, times, z = stft(
        audio,
        fs=sr,
        nperseg=1024,
        noverlap=512
    )

    magnitude = np.abs(z) + 1e-10
    power = magnitude ** 2

    # Spectral features
    centroid = np.sum(
        frequencies[:, None] * magnitude, axis=0
    ) / np.sum(magnitude, axis=0)

    bandwidth = np.sqrt(
        np.sum(
            ((frequencies[:, None] - centroid) ** 2) * magnitude,
            axis=0
        ) / np.sum(magnitude, axis=0)
    )

    cumulative = np.cumsum(magnitude, axis=0)
    total = cumulative[-1, :] + 1e-10

    rolloff_index = np.argmax(
        cumulative >= 0.85 * total[None, :], axis=0
    )
    rolloff = frequencies[rolloff_index]

    flatness = np.exp(
        np.mean(np.log(power), axis=0)
    ) / (np.mean(power, axis=0) + 1e-10)

    rms = np.sqrt(np.mean(power, axis=0))

    zcr = np.mean(
        np.abs(np.diff(np.sign(audio))) > 0
    )

    # Cepstral features
    log_spectrum = np.log(magnitude)
    cepstral = dct(log_spectrum, type=2, axis=0, norm="ortho")[:13]

    feature_vector = []

    for feature in [
        centroid, bandwidth, rolloff, flatness, rms
    ]:
        feature_vector.extend([
            np.mean(feature),
            np.std(feature),
            np.median(feature)
        ])

    feature_vector.append(zcr)

    feature_vector.extend(np.mean(cepstral, axis=1))
    feature_vector.extend(np.std(cepstral, axis=1))

    report = {
        "Duration (seconds)": round(duration, 2),
        "Sample Rate": f"{sr} Hz",
        "Spectral Centroid": round(float(np.mean(centroid)), 2),
        "Spectral Bandwidth": round(float(np.mean(bandwidth)), 2),
        "Spectral Rolloff": round(float(np.mean(rolloff)), 2),
        "Spectral Flatness": round(float(np.mean(flatness)), 5),
        "Zero Crossing Rate": round(float(zcr), 5),
        "RMS Energy": round(float(np.mean(rms)), 5)
    }

    return np.asarray(feature_vector, dtype=np.float32), report
