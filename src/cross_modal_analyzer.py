
from pathlib import Path

from src.video_audio_extractor import VideoAudioExtractor
from src.lip_movement_analyzer import LipMovementAnalyzer
from src.audio_forensics import AudioForensics

class CrossModalAnalyzer:
    def __init__(self):
        self.extractor = VideoAudioExtractor()
        self.lip_analyzer = LipMovementAnalyzer()
        self.audio_forensics = AudioForensics()

    def analyze(self, video_path):
        video_path = Path(video_path)

        if not video_path.exists():
            raise FileNotFoundError(
                f"Video not found: {video_path}"
            )

        output_dir = Path("outputs/cross_modal")
        output_dir.mkdir(parents=True, exist_ok=True)

        audio_path = output_dir / "extracted_audio.wav"

        self.extractor.extract_audio(
            video_path,
            audio_path
        )

        video_info = self.extractor.get_video_timestamps(
            video_path
        )

        lip_results = self.lip_analyzer.analyze(
            video_path
        )

        audio_results = self.audio_forensics.analyze(
            audio_path
        )

        return {
            "video_duration": video_info["duration"],
            "audio_duration": audio_results["duration_seconds"],
            "lip_analysis": lip_results,
            "audio_analysis": audio_results,
            "audio_video_duration_difference": abs(
                video_info["duration"] -
                audio_results["duration_seconds"]
            )
        }