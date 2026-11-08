import torch.nn as nn
import torch.nn.functional as F
import torch


'''

1.  Application:
    
    - UNet Decoder upsampling (UNet 解碼器上採樣)
    - ResNet feature restoration Backbone heatmap detection (ResNet 特徵還原熱圖預測)

2.  Structural:
    

    - Decoder Block Structure:

      1) ResNet Mode (Bilinear):
         Bilinear Upsample -> 2D Conv (3x3, stride=1, padding=1) -> Normalization -> ReLU -> 2D Conv (1x1, stride=1) -> Normalization -> ReLU

      2) UNet Mode (Deconvolution):
         2D Transpose Conv -> Concatenation (with skip connection) -> 2D Conv (3x3, stride=1, padding=1) -> Normalization -> ReLU -> 2D Conv (3x3, stride=1, padding=1) -> Normalization -> ReLU

    - 2 Convolution Layers Functionality in Double Convolution:
      
      1) First Layer: 
         ResNet Mode: 
         Extracts primary spatial features (c_low -> c_up)
         UNet Mode: 
         Concatenates the upper-level skip connection and compresses the doubled channels to match the target channel dimension. (c_low + c_skip -> c_up)
      2) Second Layer: 
         ResNet: 
         Compresses the concatenated channels and fuses interpolated deep features with shallow features.(c_up * 2 -> c_up)
         UNet Mode: Expand the receptive field and refine anatomical boundary representations (c_up -> c_up)

3.  Arguments:

    - c_low: lower channel (or input channel)
    - c_up: upper channel (or output channel)
    - c_skip: skip connection channel
    - up_kernel: kernel for upsampling
    - cat_conv_kernel: kernek for concatenate convolution
    - batch_norm, group_norm, instance_norm: switch of different normalization
    - mode: choose bilinear(binary linear interpolate, 雙線插值法) or deconv(ConvTranspose, 反卷積)
    
4.  Default Arguments:

    - c_skip=None
    - up_kernel=3
    - cat_conv_kernel=1
    - batch_norm=False
    - group_norm=False
    - instance_norm=False
    - mode="bilinear"

'''  

# get normalization module
def get_norm(in_channel, out_channel, bt_norm=False, gp_norm=False, ins_norm=False):
    if bt_norm:
        return nn.BatchNorm2d(out_channel)
    elif gp_norm:
        return nn.GroupNorm(num_groups=32, num_channels=out_channel)
    elif ins_norm:
        return nn.InstanceNorm2d(num_features=out_channel)
    else:
        return nn.Identity()

class UnetDoubleConv(nn.Module):
    def __init__(self, 
                in_channel, out_channel,
                kernel_up=3, kernel_cat_conv=3, 
                batch_norm=False,
                group_norm=False,
                instance_norm=False,
        ):
        super(UnetDoubleConv, self).__init__()

        self.block = nn.Sequential(
                                    nn.Conv2d(in_channel, out_channel, kernel_size=kernel_up, padding=kernel_up//2, stride=1),
                                    get_norm(in_channel, out_channel, batch_norm, group_norm, instance_norm),
                                    nn.ReLU(inplace=True),
                                    nn.Conv2d(
                                        out_channel,
                                        out_channel,
                                        kernel_size=kernel_cat_conv,
                                        padding=kernel_cat_conv//2,
                                        stride=1
                                    ),
                                    get_norm(in_channel, out_channel, batch_norm, group_norm, instance_norm),
                                    nn.ReLU(inplace=True)
                                )

    def forward(self, x):
        return self.block(x)

class ResnetDoubleConv(nn.Module):
    def __init__(self, 
                in_channel, out_channel,
                kernel_up=3, kernel_cat_conv=1, 
                batch_norm=False,
                group_norm=False,
                instance_norm=False,
        ):
        super(ResnetDoubleConv, self).__init__()

        self.up = nn.Sequential(
                                    nn.Conv2d(
                                        in_channel,
                                        out_channel,
                                        kernel_size=kernel_up,
                                        padding=kernel_up//2,
                                        stride=1
                                    ),
                                    get_norm(in_channel, out_channel, batch_norm, group_norm, instance_norm),
                                    nn.ReLU(inplace=True)
                                )
        self.cat_conv = nn.Sequential(
                                        nn.Conv2d(
                                            out_channel * 2,
                                            out_channel,
                                            kernel_size=kernel_cat_conv,
                                            padding=kernel_cat_conv//2,
                                            stride=1
                                        ),
                                        get_norm(in_channel, out_channel, batch_norm, group_norm, instance_norm),
                                        nn.ReLU(inplace=True)
                                    )
 
    '''
    def forward(self, x_low, x_up):
        x_low = self.up(F.interpolate(x_low, x_up.shape[2:], mode='bilinear', align_corners=False))
        return self.cat_conv(torch.cat((x_up, x_low), 1))
    '''

    def forward(self, x_in, x_skip):

        
        # 1. 雙線性插值強制對齊 x_skip 的長寬
        x_in_interp = F.interpolate(x_in, x_skip.shape[2:], mode='bilinear', align_corners=False)

        # 2. 第一層特徵轉換
        x_in_feature = self.up(x_in_interp)

        # 3. 淺層(x_up)與特徵轉換層(x_low_interp)拼接
        x_cat = torch.cat([x_skip, x_in_feature], 1)

        # 4. 第二層特徵融合
        return self.cat_conv(x_cat)

class CombinationModule(nn.Module):
    
    def __init__(
        self, c_low, c_up, c_skip: int = None,k_up=3, k_cat_conv=1, bh_norm=False, gp_norm=False, ins_norm=False,
        mode="bilinear" # "bilinear"(差值法) or "deconv"(反卷積)
    ):
        super(CombinationModule, self).__init__()
        if c_skip == None:
            c_skip = c_up
        
        self.mode = mode
        if self.mode == "bilinear":
            self.block = ResnetDoubleConv(c_low, c_up, k_up, k_cat_conv, bh_norm, gp_norm, ins_norm)
        elif self.mode == "deconv":
            self.up = nn.ConvTranspose2d(c_low, c_up, kernel_size=2, stride=2)
            self.cat_conv = UnetDoubleConv(c_up + c_skip, c_up, k_up, k_cat_conv, bh_norm, gp_norm, ins_norm)
    def forward(self, x_low, x_skip):
        
        if self.mode == "bilinear":
            return self.block(x_low, x_skip)
        
        elif self.mode == "deconv":
            
            # 1. 反卷積
            x_up = self.up(x_low)

            # 2. 與跳躍連接結合
            x_cat = torch.cat([x_skip, x_up], 1)

            # 3. 回傳融合後卷積
            return self.cat_conv(x_cat)


