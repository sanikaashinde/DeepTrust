
import torch
from torchvision import transforms
from PIL import Image


class ImagePreprocessor:

    def __init__(self, image_size=224):

        self.transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

    def preprocess(self, image_path):

        image = Image.open(image_path).convert("RGB")

        processed_image = self.transform(image)

        return processed_image
