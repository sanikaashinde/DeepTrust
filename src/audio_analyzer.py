
from pathlib import Path

from src.audio_predictor import AudioPredictor
from src.audio_forensics import AudioForensics
from src.audio_visualizer import AudioVisualizer


class AudioAnalyzer:
    def __init__(self):
        self.predictor = AudioPredictor()
        self.forensics = AudioForensics()
        self.visualizer = AudioVisualizer()

    def analyze(self, audio_path):
        audio_path = Path(audio_path)

        if not audio_path.exists():
            raise FileNotFoundError(
                f"Audio file not found: {audio_path}"
            )

        forensic_results = self.forensics.analyze(audio_path)

        output_dir = Path("outputs/audio_analysis")
        output_dir.mkdir(parents=True, exist_ok=True)

        waveform_path = output_dir / "waveform.png"
        spectrogram_path = output_dir / "spectrogram.png"

        self.visualizer.create_waveform(
            audio_path,
            waveform_path
        )

        self.visualizer.create_spectrogram(
            audio_path,
            spectrogram_path
        )

        prediction = None

        if self.predictor.model_loaded:
            prediction = self.predictor.predict(audio_path)

        return {
            "forensics": forensic_results,
            "prediction": prediction,
            "waveform": str(waveform_path),
            "spectrogram": str(spectrogram_path)
        }
