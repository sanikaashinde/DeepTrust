
import torch.nn as nn
from torchvision.models import resnet50, ResNet50_Weights


class ResNet50Deepfake(nn.Module):

    def __init__(self, num_classes=2):

        super().__init__()

        self.model = resnet50(weights=ResNet50_Weights.DEFAULT)

        # Freeze pretrained feature layers
        for param in self.model.parameters():
            param.requires_grad = False

        # Replace final classifier
        in_features = self.model.fc.in_features

        self.model.fc = nn.Sequential(
            nn.Linear(in_features, 256),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        return self.model(x)
