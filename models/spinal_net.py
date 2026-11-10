from .dec_net import DecNet
from . import resnet
import torch.nn as nn
import numpy as np
from . import unet
import torch

'''
Arguments:

    - heads: prediction head
        heads = {
                    'hm': args.num_classes,    # 脊椎熱圖
                    'reg': 2*args.num_classes, # 脊椎關鍵點偏移量
                    'wh': 2*4,                 # 脊椎關鍵點與中心點的距離向量
                }
    - pretrained(bool): loading pretrained weights
    - final_kernel: final output kernel size, usually set to 1 
    - down_ratio: downsample ratio
    - head_conv: channel dim of intermediate convolution layer between head and feature layer
    - mode: choose bilinear(binary linear interpolate, 雙線插值法) or deconv(ConvTranspose, 反卷積)
    
'''

class SpineNet(nn.Module):
    def __init__(self, heads, pretrained, down_ratio, final_kernel, head_conv):
        super(SpineNet, self).__init__()
        assert down_ratio in [2, 4, 8, 16] # ensure down ratio may of the number in the list
        channels = [3, 64, 64, 128, 256, 512]
        self.l1 = int(np.log2(down_ratio))
        self.base_network = resnet.resnet34(pretrained=pretrained)
        self.dec_net = DecNet(heads, final_kernel, head_conv, channels[self.l1], mode="bilinear")


    def forward(self, x):
        x = self.base_network(x)
        dec_dict = self.dec_net(x)
        return dec_dict

class SpineUNet(nn.Module):
    def __init__(self, heads, down_ratio, final_kernel, head_conv):
        super(SpineUNet, self).__init__()
        assert down_ratio in [2, 4, 8, 16] # ensure down ratio may of the number in the list
        channels = [3, 64, 128, 256, 512]
        self.l1 = int(np.log2(down_ratio))
        self.base_network = unet.unet(in_channels=3, down_ratio=down_ratio)
        self.dec_net = DecNet(heads, final_kernel, head_conv, channels[self.l1], mode="deconv")
    def forward(self, x):
            x = self.base_network(x)
            dec_dict = self.dec_net(x)
            return dec_dict



