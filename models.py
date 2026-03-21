import torch
import torch.nn as nn

class EncoderBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv3d(in_ch, out_ch, 3, padding=1),
            nn.ReLU(),
            nn.Conv3d(out_ch, out_ch, 3, padding=1),
            nn.ReLU()
        )
        self.pool = nn.MaxPool3d(2)

    def forward(self, x):
        x = self.conv(x)
        p = self.pool(x)
        return x, p

class DecoderBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.up = nn.ConvTranspose3d(in_ch, out_ch, 2, stride=2)
        self.conv = nn.Sequential(
            nn.Conv3d(in_ch + out_ch, out_ch, 3, padding=1),
            nn.ReLU(),
            nn.Conv3d(out_ch, out_ch, 3, padding=1),
            nn.ReLU()
        )

    def forward(self, x, skip):
        x = self.up(x)
        x = torch.cat([x, skip], dim=1)
        x = self.conv(x)
        return x

class SignalReconstructor(nn.Module):
    def __init__(self, chs=(32, 64, 128)):
        super().__init__()
        self.enc1 = EncoderBlock(2, chs[0])
        self.enc2 = EncoderBlock(chs[0], chs[1])
        self.enc3 = EncoderBlock(chs[1], chs[2])
        self.bottleneck = nn.Sequential(
            nn.Conv3d(chs[2], chs[2], 3, padding=1),
            nn.ReLU(),
            nn.Conv3d(chs[2], chs[2], 3, padding=1),
            nn.ReLU()
        )
        self.dec3 = DecoderBlock(chs[2], chs[1])
        self.dec2 = DecoderBlock(chs[1], chs[0])
        self.dec1 = DecoderBlock(chs[0], 2)

    def forward(self, x):
        s1, p1 = self.enc1(x)
        s2, p2 = self.enc2(p1)
        s3, p3 = self.enc3(p2)
        b = self.bottleneck(p3)
        d3 = self.dec3(b, s3)
        d2 = self.dec2(d3, s2)
        d1 = self.dec1(d2, s1)
        return d1

    def get_encoder_features(self, x):
        s1, p1 = self.enc1(x)
        s2, p2 = self.enc2(p1)
        s3, p3 = self.enc3(p2)
        return [s1, s2, s3, p3]  # feature maps at different levels