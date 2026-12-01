import torch.nn as nn
import torchvision.models as models

from coord_att import CoordAtt
from strip_pooling import StripPooling


class FinalModel(nn.Module):
    """EfficientNet-B0 backbone + Strip Pooling + Coordinate Attention + classifier."""

    def __init__(self, num_classes=4, use_sp=True, use_ca=True, pretrained=False):
        super().__init__()
        weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = models.efficientnet_b0(weights=weights)
        self.features = backbone.features

        in_channels = 1280
        self.use_sp = use_sp
        self.use_ca = use_ca

        if use_sp:
            self.strip = StripPooling(in_channels)
        if use_ca:
            self.ca = CoordAtt(in_channels)

        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Dropout(0.5),
            nn.Linear(in_channels, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        if self.use_sp:
            x = self.strip(x)
        if self.use_ca:
            x = self.ca(x)
        return self.classifier(x)
