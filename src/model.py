import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights

def build_model(pretrained=True):
    weights = ResNet18_Weights.DEFAULT if pretrained else None
    model = resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, 2)
    return model
