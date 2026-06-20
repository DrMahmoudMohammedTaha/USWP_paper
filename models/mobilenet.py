import torch
import torch.nn as nn

try:
    import torchvision.models as models
    TORCHVISION_AVAILABLE = True
except ImportError:
    TORCHVISION_AVAILABLE = False

class DepthwiseSeparableConv(nn.Module):
    """
    Standard Depthwise Separable Convolution block.
    Reduces parameters and computations in alignment with MobileNet design philosophy.
    """
    def __init__(self, in_channels, out_channels, stride=1):
        super(DepthwiseSeparableConv, self).__init__()
        self.depthwise = nn.Conv2d(
            in_channels, in_channels, kernel_size=3, stride=stride, 
            padding=1, groups=in_channels, bias=False
        )
        self.pointwise = nn.Conv2d(
            in_channels, out_channels, kernel_size=1, stride=1, 
            padding=0, bias=False
        )
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        out = self.depthwise(x)
        out = self.pointwise(out)
        out = self.bn(out)
        out = self.relu(out)
        return out


class CustomMobileNetFallback(nn.Module):
    """
    A lightweight, self-contained MobileNet-like architecture using Depthwise Separable Convolutions.
    Used if torchvision is unavailable or failed to load.
    Inputs: [Batch, 1, 88, 88]
    Outputs: [Batch, num_classes]
    """
    def __init__(self, num_classes=4):
        super(CustomMobileNetFallback, self).__init__()
        
        # Initial standard convolution
        self.conv1 = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True)
        ) # 88x88 -> 44x44
        
        # Depthwise Separable blocks
        self.features = nn.Sequential(
            DepthwiseSeparableConv(16, 32, stride=1),
            DepthwiseSeparableConv(32, 64, stride=2),  # 44x44 -> 22x22
            DepthwiseSeparableConv(64, 64, stride=1),
            DepthwiseSeparableConv(64, 128, stride=2), # 22x22 -> 11x11
            DepthwiseSeparableConv(128, 128, stride=1),
            DepthwiseSeparableConv(128, 256, stride=2), # 11x11 -> 5x5
            DepthwiseSeparableConv(256, 256, stride=1),
        )
        
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        
        self.classifier = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        x = self.conv1(x)
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x


class MobileNetGEI(nn.Module):
    """
    MobileNet-based classifier adapted for Gait Energy Images.
    Loads torchvision's MobileNetV3 small and modifies:
    - Input channel: changed from 3 (RGB) to 1 (Grayscale)
    - Output classes: changed from 1000 to num_classes (4)
    Falls back to a custom depthwise-separable network if torchvision is not available.
    """
    def __init__(self, num_classes=4, use_fallback=False):
        super(MobileNetGEI, self).__init__()
        self.use_fallback = use_fallback or (not TORCHVISION_AVAILABLE)
        
        if not self.use_fallback:
            try:
                print("Loading MobileNetV3-Small from torchvision...")
                # Try loading mobilenet_v3_small without pre-trained weights
                self.model = models.mobilenet_v3_small(weights=None)
                
                # 1. Modify the first conv layer (index 0, 0 in features)
                orig_conv = self.model.features[0][0]
                self.model.features[0][0] = nn.Conv2d(
                    in_channels=1, # Change to 1 channel for grayscale GEI
                    out_channels=orig_conv.out_channels,
                    kernel_size=orig_conv.kernel_size,
                    stride=orig_conv.stride,
                    padding=orig_conv.padding,
                    bias=orig_conv.bias is not None
                )
                
                # 2. Modify the classifier linear head (last layer of classifier)
                in_features = self.model.classifier[-1].in_features
                self.model.classifier[-1] = nn.Linear(in_features, num_classes)
                
            except Exception as e:
                print(f"[Warning] Failed to load torchvision MobileNet: {e}. Switching to custom fallback.")
                self.use_fallback = True
                
        if self.use_fallback:
            print("Using custom depthwise-separable MobileNet fallback architecture.")
            self.model = CustomMobileNetFallback(num_classes=num_classes)

    def forward(self, x):
        return self.model(x)
