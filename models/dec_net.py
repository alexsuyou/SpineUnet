import torch.nn as nn
import torch
from .model_parts import CombinationModule

'''
Arguments:

    - heads: prediction head
        heads = {
                'hm': args.num_classes,             # 脊椎熱圖
                'reg': 2 * args.num_classes,        # 脊椎關鍵點偏移量
                'wh': 2 * 4 * args.num_classes,     # 脊椎關鍵點與中心點的距離
                }
    - final_kernel: final output kernel size, usually set to 1 
    - head_conv: channel dim of intermediate convolution layer between head and feature layer
    - channel: numbers of input channels fed into the heads
    - mode: choose bilinear(binary linear interpolate, 雙線插值法) or deconv(ConvTranspose, 反卷積)
    
'''
class DecNet(nn.Module):
    def __init__(self, heads, final_kernel, head_conv, channel, mode):
        super(DecNet, self).__init__()
        self.heads = heads
        self.mode = mode

        # Give different skip channel requirement according to different mode
        if self.mode == "deconv":
            # Unet: skip_c4=512, skip_c3=256, skip_c2=128
            skip_c4, skip_c3, skip_c2 = 512, 256, 128
        elif self.mode == "bilinear":
            # ResNet: skip_c4=256, skip_c3=128, skip_c2=64
            skip_c4, skip_c3, skip_c2 = 256, 128, 64
        else:
            raise ValueError(f"未支援的 mode: {mode}，請選擇 'deconv' 或 'bilinear'")
        
        self.dec_c2 = CombinationModule(128, 64, c_skip=skip_c2, gp_norm=True, mode=self.mode)
        self.dec_c3 = CombinationModule(256, 128, c_skip=skip_c3, gp_norm=True, mode=self.mode)
        self.dec_c4 = CombinationModule(512, 256, c_skip=skip_c4, gp_norm=True, mode=self.mode)
        
        for head in self.heads:
            classes = self.heads[head]
            # wh need to predict 8 channel displacment vector from centeral node to 4 corner node in each vertabate
            # we can to use larger kernel size to aggregate border spatial context
            if head == 'wh': 
                fc = nn.Sequential(nn.Conv2d(channel, head_conv, kernel_size=7, padding=7//2, bias=True),
                                   nn.ReLU(inplace=True),
                                   nn.Conv2d(head_conv, classes, kernel_size=7, padding=7//2, bias=True))
            else:
                fc = nn.Sequential(nn.Conv2d(channel, head_conv, kernel_size=3, padding=1, bias=True),
                                   nn.ReLU(inplace=True),
                                   nn.Conv2d(head_conv, classes, kernel_size=final_kernel, stride=1,
                                             padding=final_kernel // 2, bias=True))
            if 'hm' in head:
                fc[-1].bias.data.fill_(-2.19) # Suppressing background noise of heat map for following sigmoid function
            else:
                self.fill_fc_weights(fc) 

            self.__setattr__(head, fc)

    # Eliminates random directional biases by setting initial prediction at (0,0)
    def fill_fc_weights(self, layers):
        for m in layers.modules():
            if isinstance(m, nn.Conv2d):
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)


    def forward(self, x):
        if self.mode == "bilinear":
            c4_combine = self.dec_c4(x[-1], x[-2])
            c3_combine = self.dec_c3(c4_combine, x[-3])
            final_combine = self.dec_c2(c3_combine, x[-4])
        else:
            c4_combine = self.dec_c4(x[-1], x[-2])
            final_combine = self.dec_c3(c4_combine, x[-3])
        dec_dict = {} # output dict
        for head in self.heads:
            # same as:
            # layer = self.__getattr__(head)
            # dec_dict[head] = layer(c2_combine)
            dec_dict[head] = self.__getattr__(head)(final_combine) 
            if 'hm' in head:
                dec_dict[head] = torch.sigmoid(dec_dict[head])
        return dec_dict