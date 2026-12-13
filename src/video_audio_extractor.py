
import cv2
import subprocess
from pathlib import Path

class VideoAudioExtractor:
    def extract_audio(self, video_path, output_path):
        video_path = Path(video_path)
        output_path = Path(output_path)

        output_path.parent.mkdir(parents=True, exist_ok=True)

        command = [
            "ffmpeg",
            "-y",
            "-i", str(video_path),
            "-vn",
            "-ac", "1",
            "-ar", "16000",
            "-c:a", "pcm_s16le",
            str(output_path)
        ]

        result = subprocess.run(
            command,
            capture_output=True,
            text=True
        )

        if result.returncode != 0:
            raise RuntimeError(
                "Audio extraction failed: " + result.stderr[-1000:]
            )

        if not output_path.exists():
            raise RuntimeError("Extracted audio file was not created")

        return str(output_path)

    def get_video_timestamps(self, video_path, frame_interval=5):
        capture = cv2.VideoCapture(str(video_path))

        if not capture.isOpened():
            raise ValueError("Unable to open video")

        fps = capture.get(cv2.CAP_PROP_FPS)
        total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))

        if fps <= 0:
            capture.release()
            raise ValueError("Invalid video frame rate")

        timestamps = [
            frame / fps
            for frame in range(0, total_frames, frame_interval)
        ]

        capture.release()

        return {
            "fps": float(fps),
            "duration": total_frames / fps,
            "timestamps": timestamps
        }