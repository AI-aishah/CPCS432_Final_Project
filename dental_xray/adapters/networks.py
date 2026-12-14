"""Inference architectures from Aishah’s Assignment 1 and Part 5 notebook."""
from torch import Tensor, nn
import torch
from torch.nn import functional as F
from torchvision.models import resnet18


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


class SmallLesionCNN(nn.Module):
    """Three convolution blocks followed by a 32-unit classifier head."""

    def __init__(self, dropout_probability: float = 0.0) -> None:
        super().__init__()
        require(0.0 <= dropout_probability < 1.0, "Dropout probability must be in [0, 1).")
        self.dropout_probability = float(dropout_probability)
        self.features = nn.Sequential(
            nn.Conv2d(1, 8, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(8, 16, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 4 * 4, 32),
            nn.ReLU(inplace=True),
            nn.Dropout(p=self.dropout_probability),
            nn.Linear(32, 3),
        )

    def forward(self, inputs: Tensor) -> Tensor:
        return self.classifier(self.features(inputs))


class ConvBlock(nn.Module):

    def __init__(self, in_channels, out_channels):

        super().__init__()

        self.block = nn.Sequential(

            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                padding=1,
                bias=False
            ),

            nn.BatchNorm2d(out_channels),

            nn.ReLU(inplace=True),

            nn.Conv2d(
                out_channels,
                out_channels,
                kernel_size=3,
                padding=1,
                bias=False
            ),

            nn.BatchNorm2d(out_channels),

            nn.ReLU(inplace=True)
        )

    def forward(self, x):

        return self.block(x)


class DecoderBlock(nn.Module):

    def __init__(
        self,
        in_channels,
        skip_channels,
        out_channels
    ):

        super().__init__()

        self.conv = ConvBlock(
            in_channels + skip_channels,
            out_channels
        )

    def forward(self, x, skip):

        x = F.interpolate(
            x,
            size=skip.shape[-2:],
            mode="bilinear",
            align_corners=False
        )

        x = torch.cat(
            [x, skip],
            dim=1
        )

        return self.conv(x)


class UNetResNet18(nn.Module):

    def __init__(self, weights=None):

        super().__init__()

        # ResNet18 encoder
        self.encoder = resnet18(
            weights=weights
        )

        # Remove classification components
        self.encoder.fc = nn.Identity()
        self.encoder.avgpool = nn.Identity()

        # U-Net decoder
        self.decoder1 = DecoderBlock(
            512, 256, 256
        )

        self.decoder2 = DecoderBlock(
            256, 128, 128
        )

        self.decoder3 = DecoderBlock(
            128, 64, 64
        )

        self.decoder4 = DecoderBlock(
            64, 64, 32
        )

        # Full-resolution segmentation head
        self.segmentation_head = nn.Sequential(

            nn.Conv2d(
                32,
                16,
                kernel_size=3,
                padding=1,
                bias=False
            ),

            nn.BatchNorm2d(16),

            nn.ReLU(inplace=True),

            nn.Conv2d(
                16,
                1,
                kernel_size=1
            )
        )

    def forward(self, x, return_shapes=False):

        input_size = x.shape[-2:]

        # Encoder
        e0 = self.encoder.relu(
            self.encoder.bn1(
                self.encoder.conv1(x)
            )
        )

        e1 = self.encoder.layer1(
            self.encoder.maxpool(e0)
        )

        e2 = self.encoder.layer2(e1)

        e3 = self.encoder.layer3(e2)

        e4 = self.encoder.layer4(e3)

        # Decoder with skip connections
        d1 = self.decoder1(e4, e3)

        d2 = self.decoder2(d1, e2)

        d3 = self.decoder3(d2, e1)

        d4 = self.decoder4(d3, e0)

        # Restore original spatial resolution
        d5 = F.interpolate(
            d4,
            size=input_size,
            mode="bilinear",
            align_corners=False
        )

        logits = self.segmentation_head(d5)

        if return_shapes:

            shapes = {
                "input": tuple(x.shape),
                "encoder_stem": tuple(e0.shape),
                "encoder_layer1": tuple(e1.shape),
                "encoder_layer2": tuple(e2.shape),
                "encoder_layer3": tuple(e3.shape),
                "encoder_layer4": tuple(e4.shape),
                "decoder1": tuple(d1.shape),
                "decoder2": tuple(d2.shape),
                "decoder3": tuple(d3.shape),
                "decoder4": tuple(d4.shape),
                "full_resolution": tuple(d5.shape),
                "output_logits": tuple(logits.shape)
            }

            return logits, shapes

        return logits
