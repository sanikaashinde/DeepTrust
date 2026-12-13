
from pathlib import Path

from src.frequency_analyzer import FrequencyAnalyzer
from src.texture_analyzer import TextureAnalyzer
from src.edge_analyzer import EdgeAnalyzer


class ImageForensicAnalyzer:

    def __init__(self):

        self.frequency = FrequencyAnalyzer()
        self.texture = TextureAnalyzer()
        self.edge = EdgeAnalyzer()

    def analyze(self, image_path):

        image_path = Path(image_path)

        if not image_path.exists():
            raise FileNotFoundError(
                f"Image not found: {image_path}"
            )

        output_dir = Path("outputs/image_forensics")

        output_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        frequency_result = self.frequency.analyze(
            image_path,
            output_dir / "frequency.png"
        )

        texture_result = self.texture.analyze(
            image_path
        )

        edge_result = self.edge.analyze(
            image_path,
            output_dir / "edges.png"
        )

        return {
            "frequency": frequency_result,
            "texture": texture_result,
            "edges": edge_result
        }
