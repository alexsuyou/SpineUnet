import torch
import torch.nn as nn
from .model_parts import UnetDoubleConv


class unet(nn.Module):
    def __init__(self, in_channels=3, down_ratio=4):
        super().__init__()
        self.down_ratio = down_ratio

        # ---- Encoder ----
        self.inc = UnetDoubleConv(in_channels, 64) # 初始特徵值提取
        self.down1 = nn.Sequential(nn.MaxPool2d(2), UnetDoubleConv(64, 128))
        self.down2 = nn.Sequential(nn.MaxPool2d(2), UnetDoubleConv(128, 256))
        self.down3 = nn.Sequential(nn.MaxPool2d(2), UnetDoubleConv(256, 512))
        self.down4 = nn.Sequential(nn.MaxPool2d(2), UnetDoubleConv(512, 512))

    def forward(self, x):
        x0 = self.inc(x)
        x1 = self.down1(x0)
        x2 = self.down2(x1)
        x3 = self.down3(x2)
        x4 = self.down4(x3)

        return [x0, x1, x2, x3, x4]

