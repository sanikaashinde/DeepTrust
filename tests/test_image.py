
from pathlib import Path
from PIL import Image
from src.image_preprocessor import ImagePreprocessor

def test_image_preprocessing():
    root = Path(__file__).resolve().parent.parent
    sample = next((root / "data/raw/images/real_vs_fake/test/real").glob("*.jpg"))
    tensor = ImagePreprocessor().preprocess(sample)
    assert tuple(tensor.shape) == (3,224,224)