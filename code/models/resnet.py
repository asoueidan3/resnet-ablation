"""
resnet.py — ResNet for CIFAR-10 following He et al. (2016) exactly.
 
Architecture (from paper, Section 4.2):
  - Input: 32×32 RGB images
  - First layer: 3×3 conv, 16 filters
  - 3 stages of 2n layers each (filter sizes: 16, 32, 64)
  - Global average pooling → 10-class FC
  - Total layers: 6n + 2
 
Supported depths:
  n=3  → ResNet-20
  n=9  → ResNet-56
  n=18 → ResNet-110
 
Block type is configurable: plain / identity / projection / concat
"""
 
import torch
import torch.nn as nn
from .blocks import get_block
 
DEPTH_TO_N = {20: 3, 32: 5, 44: 7, 56: 9, 110: 18}
 
class ResNetCIFAR(nn.Module):
    def __init__(self, n: int = 3, block_type: str = "identity",
                 num_classes: int = 10):
        super().__init__()
        self.block_type = block_type
        self.n          = n
        Block           = get_block(block_type)
 
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, stride=1,
                               padding=1, bias=False)
        self.bn1   = nn.BatchNorm2d(16)
        self.relu  = nn.ReLU(inplace=True)
 
        self.layer1 = self._make_layer(Block, in_planes=16,  planes=16,  n=n, stride=1)
        self.layer2 = self._make_layer(Block, in_planes=16,  planes=32,  n=n, stride=2)
        self.layer3 = self._make_layer(Block, in_planes=32,  planes=64,  n=n, stride=2)
 
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc      = nn.Linear(64 * Block.expansion, num_classes)
        self._init_weights()
 
    def _make_layer(self, Block, in_planes, planes, n, stride):
        layers = []
        layers.append(Block(in_planes, planes, stride=stride))
        for _ in range(1, n):
            layers.append(Block(planes, planes, stride=1))
        return nn.Sequential(*layers)
 
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)
 
    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.avgpool(out)
        out = torch.flatten(out, 1)
        return self.fc(out)
 
    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
 
    def __repr__(self):
        depth = 6 * self.n + 2
        return (f"ResNetCIFAR(depth={depth}, block='{self.block_type}', "
                f"params={self.count_parameters():,})")
 
 
def resnet20(block_type="identity", **kwargs):
    return ResNetCIFAR(n=3, block_type=block_type, **kwargs)
 
def resnet56(block_type="identity", **kwargs):
    return ResNetCIFAR(n=9, block_type=block_type, **kwargs)
 
def resnet110(block_type="identity", **kwargs):
    return ResNetCIFAR(n=18, block_type=block_type, **kwargs)
 
def build_model(depth: int, block_type: str, **kwargs):
    if depth not in DEPTH_TO_N:
        raise ValueError(f"Unsupported depth {depth}. Choose from {list(DEPTH_TO_N)}")
    return ResNetCIFAR(n=DEPTH_TO_N[depth], block_type=block_type, **kwargs)