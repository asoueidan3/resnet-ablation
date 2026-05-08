"""
blocks.py — Four residual block variants for skip-connection ablation study.
 
Variants:
  - PlainBlock       : no skip connection (vanilla conv stack)
  - IdentityBlock    : identity shortcut (He et al. Option A — zero-pad on dim mismatch)
  - ProjectionBlock  : 1x1 conv shortcut on every block (He et al. Option B)
  - ConcatBlock      : concatenation-based shortcut (DenseNet-lite style, our extension)
"""
 
import torch
import torch.nn as nn
import torch.nn.functional as F
 
 
def conv3x3(in_planes: int, out_planes: int, stride: int = 1) -> nn.Conv2d:
    return nn.Conv2d(in_planes, out_planes, kernel_size=3,
                     stride=stride, padding=1, bias=False)
 
def conv1x1(in_planes: int, out_planes: int, stride: int = 1) -> nn.Conv2d:
    return nn.Conv2d(in_planes, out_planes, kernel_size=1,
                     stride=stride, bias=False)
 
 
class PlainBlock(nn.Module):
    expansion = 1
    def __init__(self, in_planes: int, planes: int, stride: int = 1):
        super().__init__()
        self.conv1 = conv3x3(in_planes, planes, stride)
        self.bn1   = nn.BatchNorm2d(planes)
        self.conv2 = conv3x3(planes, planes)
        self.bn2   = nn.BatchNorm2d(planes)
    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out)
 
 
class IdentityBlock(nn.Module):
    expansion = 1
    def __init__(self, in_planes: int, planes: int, stride: int = 1):
        super().__init__()
        self.conv1 = conv3x3(in_planes, planes, stride)
        self.bn1   = nn.BatchNorm2d(planes)
        self.conv2 = conv3x3(planes, planes)
        self.bn2   = nn.BatchNorm2d(planes)
        self.stride    = stride
        self.in_planes = in_planes
        self.planes    = planes
    def forward(self, x):
        identity = x
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.stride != 1 or self.in_planes != self.planes:
            identity = F.avg_pool2d(x, kernel_size=self.stride, stride=self.stride,
                                    ceil_mode=True)
            pad = self.planes - identity.size(1)
            identity = F.pad(identity, (0, 0, 0, 0, 0, pad))
        return F.relu(out + identity)
 
 
class ProjectionBlock(nn.Module):
    expansion = 1
    def __init__(self, in_planes: int, planes: int, stride: int = 1):
        super().__init__()
        self.conv1    = conv3x3(in_planes, planes, stride)
        self.bn1      = nn.BatchNorm2d(planes)
        self.conv2    = conv3x3(planes, planes)
        self.bn2      = nn.BatchNorm2d(planes)
        self.shortcut = nn.Sequential(
            conv1x1(in_planes, planes, stride),
            nn.BatchNorm2d(planes)
        )
    def forward(self, x):
        return F.relu(self.bn2(self.conv2(F.relu(self.bn1(self.conv1(x))))) + self.shortcut(x))
 
 
class ConcatBlock(nn.Module):
    expansion = 1
    def __init__(self, in_planes: int, planes: int, stride: int = 1):
        super().__init__()
        self.conv1  = conv3x3(in_planes, planes, stride)
        self.bn1    = nn.BatchNorm2d(planes)
        self.conv2  = conv3x3(planes, planes)
        self.bn2    = nn.BatchNorm2d(planes)
        self.stride    = stride
        self.in_planes = in_planes
        self.planes    = planes
        needs_proj = (stride != 1 or in_planes != planes)
        if needs_proj:
            self.shortcut_proj = nn.Sequential(
                conv1x1(in_planes, planes, stride),
                nn.BatchNorm2d(planes)
            )
        else:
            self.shortcut_proj = nn.Identity()
        self.fusion = nn.Sequential(
            conv1x1(planes * 2, planes),
            nn.BatchNorm2d(planes)
        )
    def forward(self, x):
        identity = self.shortcut_proj(x)
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = torch.cat([identity, out], dim=1)
        return F.relu(self.fusion(out))
 
 
BLOCK_REGISTRY = {
    "plain":      PlainBlock,
    "identity":   IdentityBlock,
    "projection": ProjectionBlock,
    "concat":     ConcatBlock,
}
 
def get_block(name: str) -> nn.Module:
    if name not in BLOCK_REGISTRY:
        raise KeyError(f"Unknown block type '{name}'. Choose from: {list(BLOCK_REGISTRY.keys())}")
    return BLOCK_REGISTRY[name]