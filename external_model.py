"""
Adapter for the externally trained 6-patient NPC checkpoint
(model_CHUM-001_CHUM-002_CHUM-006_CHUM-007_CHUM-008_CHUM-010.pt).

Architecture (reverse-engineered from the state dict):
    enc1..enc3, bottleneck, dec1..dec3: Block with layers
    [conv3d, GroupNorm, ReLU, conv3d, GroupNorm, ReLU]
    Channels: enc 2->16->32->64, bottleneck 64->128, decs concat skip.
    Upsampling is parameter-free (interpolate).
    head: 1x1x1 conv 16 -> 3 classes (0 bg, 1 GTVp, 2 GTVn).

Reported by its training run: val Dice 0.695 (GTVp 0.745, GTVn 0.644).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class ExtBlock(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv3d(cin, cout, 3, padding=1, bias=False),
            nn.GroupNorm(min(8, cout), cout),
            nn.ReLU(inplace=True),
            nn.Conv3d(cout, cout, 3, padding=1, bias=False),
            nn.GroupNorm(min(8, cout), cout),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.layers(x)


class ExtUNet(nn.Module):
    def __init__(self, cin=2, classes=3):
        super().__init__()
        self.enc1 = ExtBlock(cin, 16)
        self.enc2 = ExtBlock(16, 32)
        self.enc3 = ExtBlock(32, 64)
        self.bottleneck = ExtBlock(64, 128)
        self.dec3 = ExtBlock(64 + 128, 64)
        self.dec2 = ExtBlock(32 + 64, 32)
        self.dec1 = ExtBlock(16 + 32, 16)
        self.head = nn.Conv3d(16, classes, 1)

    def forward(self, x):
        s1 = self.enc1(x)
        s2 = self.enc2(F.max_pool3d(s1, 2))
        s3 = self.enc3(F.max_pool3d(s2, 2))
        b = self.bottleneck(F.max_pool3d(s3, 2))
        d3 = self.dec3(torch.cat([F.interpolate(b, s3.shape[2:], mode="trilinear", align_corners=False), s3], 1))
        d2 = self.dec2(torch.cat([F.interpolate(d3, s2.shape[2:], mode="trilinear", align_corners=False), s2], 1))
        d1 = self.dec1(torch.cat([F.interpolate(d2, s1.shape[2:], mode="trilinear", align_corners=False), s1], 1))
        return self.head(d1)


def load_extunet(path):
    """Load the external checkpoint (zip-format .pt works with torch.load).
    Maps 'enc1.layers.0.weight' -> 'enc1.layers.0.weight' (identical naming)."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    sd = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
    model = ExtUNet()
    model.load_state_dict(sd, strict=True)
    model.eval()
    return model
