from __future__ import print_function
import torch
import torch.nn as nn
import torch.utils.data
from torch.autograd import Variable
import torch.nn.functional as F
from .submodule import *
import math
import gc
import time
import timm


class SubModule(nn.Module):
    def __init__(self):
        super(SubModule, self).__init__()

    def weight_init(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                n = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                m.weight.data.normal_(0, math.sqrt(2. / n))
            elif isinstance(m, nn.Conv3d):
                n = m.kernel_size[0] * m.kernel_size[1] * m.kernel_size[2] * m.out_channels
                m.weight.data.normal_(0, math.sqrt(2. / n))
            elif isinstance(m, nn.BatchNorm2d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()
            elif isinstance(m, nn.BatchNorm3d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()


class Feature(SubModule):
    def __init__(self):
        super(Feature, self).__init__()
        pretrained = True
        model = timm.create_model('mobilenetv2_100', pretrained=pretrained, features_only=True)
        layers = [1, 2, 3, 5, 6]
        chans = [16, 24, 32, 96, 160]
        self.conv_stem = model.conv_stem
        self.bn1 = model.bn1
        self.act1 = model.act1

        self.block0 = torch.nn.Sequential(*model.blocks[0:layers[0]])
        self.block1 = torch.nn.Sequential(*model.blocks[layers[0]:layers[1]])
        self.block2 = torch.nn.Sequential(*model.blocks[layers[1]:layers[2]])
        self.block3 = torch.nn.Sequential(*model.blocks[layers[2]:layers[3]])
        self.block4 = torch.nn.Sequential(*model.blocks[layers[3]:layers[4]])

        self.deconv32_16 = Conv2x(chans[4], chans[3], deconv=True, concat=True)

    def forward(self, x):
        x = self.act1(self.bn1(self.conv_stem(x)))
        x2 = self.block0(x)
        x4 = self.block1(x2)
        x8 = self.block2(x4)
        x16 = self.block3(x8)
        x32 = self.block4(x16)
        return [x4, x8, x16, x32]


class FeatUp(SubModule):
    def __init__(self):
        super(FeatUp, self).__init__()
        chans = [16, 24, 32, 96, 160]
        self.deconv32_16 = Conv2x(chans[4], chans[3], deconv=True, concat=True)
        self.deconv16_8 = Conv2x(chans[3] * 2, chans[2], deconv=True, concat=True)
        self.deconv8_4 = Conv2x(chans[2] * 2, chans[1], deconv=True, concat=True)
        self.conv4 = BasicConv(chans[1] * 2, chans[1] * 2, kernel_size=3, stride=1, padding=1)

        self.weight_init()

    def forward(self, featL, featR=None):
        x4, x8, x16, x32 = featL
        y4, y8, y16, y32 = featR

        x16 = self.deconv32_16(x32, x16)
        y16 = self.deconv32_16(y32, y16)

        x8 = self.deconv16_8(x16, x8)
        y8 = self.deconv16_8(y16, y8)
        x4 = self.deconv8_4(x8, x4)
        y4 = self.deconv8_4(y8, y4)
        x4 = self.conv4(x4)
        y4 = self.conv4(y4)

        return [x4, x8, x16, x32], [y4, y8, y16, y32]


class Context_Geometry_Fusion(SubModule):
  def __init__(self, cv_chan, im_chan, reduction=32):
    super(Context_Geometry_Fusion, self).__init__()

    # =========================================================
    # Coordinate Attention
    # =========================================================
    ca_chan = max(8, im_chan // reduction)

    self.ca_conv1 = nn.Conv2d(im_chan, ca_chan, kernel_size=1, stride=1, padding=0, bias=False)

    self.ca_bn1 = nn.BatchNorm2d(ca_chan)

    self.ca_conv_h = nn.Conv2d(ca_chan, im_chan, kernel_size=1, stride=1, padding=0, bias=True)

    self.ca_conv_w = nn.Conv2d(ca_chan, im_chan, kernel_size=1, stride=1, padding=0, bias=True)

    self.semantic = nn.Sequential(
      BasicConv(im_chan, im_chan // 2, kernel_size=1, stride=1, padding=0),
      nn.Conv2d(im_chan // 2, cv_chan, kernel_size=1)
    )

    # =========================================================
    # 多尺度分支
    # =========================================================
    # 1 x 3 x 3
    self.att3 = BasicConv(cv_chan, cv_chan, is_3d=True, bn=True, relu=True, kernel_size=(1, 3, 3),
      padding=(0, 1, 1),
      stride=1,
      dilation=1
    )

    # 1 x 5 x 5
    self.att5 = BasicConv(cv_chan, cv_chan, is_3d=True, bn=True, relu=True, kernel_size=(1, 5, 5),
      padding=(0, 2, 2),
      stride=1,
      dilation=1
    )

    # 1 x 7 x 7
    self.att7 = BasicConv( cv_chan, cv_chan, is_3d=True, bn=True, relu=True, kernel_size=(1, 7, 7),
      padding=(0, 3, 3),
      stride=1,
      dilation=1
    )

    # =========================================================
    # 多尺度特征融合
    #
    # 3C -> C
    # =========================================================
    self.att_fusion = nn.Sequential(
      BasicConv(cv_chan * 3, cv_chan, is_3d=True, bn=True, relu=True, kernel_size=1, padding=0, stride=1),
      nn.Conv3d(cv_chan, cv_chan, kernel_size=1, stride=1, padding=0, bias=False)
    )

    # =========================================================
    # 原始 CGI-Stereo aggregation
    # =========================================================
    self.agg = BasicConv(cv_chan, cv_chan, is_3d=True, bn=True, relu=True, kernel_size=(1, 5, 5),
      padding=(0, 2, 2),
      stride=1,
      dilation=1
    )

    self.weight_init()

  # ===========================================================
  # Coordinate Attention
  # ===========================================================
  def _coord_att(self, x):
    """
    Coordinate Attention

    input:
        x: [B, C, H, W]

    output:
        x: [B, C, H, W]
    """

    identity = x

    _, _, h, w = x.shape

    # ---------------------------------------------------------
    # H方向特征
    #
    # 沿W方向平均
    #
    # [B,C,H,W]
    # ->
    # [B,C,H,1]
    # ---------------------------------------------------------
    x_h = torch.mean(x, dim=3, keepdim=True)

    # ---------------------------------------------------------
    # W方向特征
    #
    # 沿H方向平均
    #
    # [B,C,H,W]
    # ->
    # [B,C,1,W]
    # ---------------------------------------------------------
    x_w = torch.mean(x, dim=2, keepdim=True)

    # [B,C,1,W]
    # ->
    # [B,C,W,1]
    x_w = x_w.permute(0, 1, 3, 2)

    # ---------------------------------------------------------
    # H / W 特征拼接
    #
    # [B,C,H+W,1]
    # ---------------------------------------------------------
    y = torch.cat([x_h, x_w], dim=2)

    # ---------------------------------------------------------
    # 1x1 Conv
    # ---------------------------------------------------------
    y = self.ca_conv1(y)

    y = self.ca_bn1(y)

    # h-swish
    y = y * F.relu6(
      y + 3.0,
      inplace=True
    ) / 6.0

    # ---------------------------------------------------------
    # 将H和W方向重新拆开
    # ---------------------------------------------------------
    x_h, x_w = torch.split(y, [h, w], dim=2)

    # [B,C,W,1]
    # ->
    # [B,C,1,W]
    x_w = x_w.permute(0, 1, 3, 2)

    # ---------------------------------------------------------
    # H方向注意力
    # ---------------------------------------------------------
    a_h = torch.sigmoid(self.ca_conv_h(x_h))

    # ---------------------------------------------------------
    # W方向注意力
    # ---------------------------------------------------------
    a_w = torch.sigmoid(self.ca_conv_w(x_w))

    # ---------------------------------------------------------
    # Coordinate Attention
    # ---------------------------------------------------------
    out = identity * a_h * a_w

    return out


  def forward(self, cv, feat):
    """
    cv:
        [B, cv_chan, D, H, W]

    feat:
        [B, im_chan, H, W]
    """
    # =========================================================
    # 1. Coordinate Attention
    # =========================================================
    feat = self._coord_att(feat)

    # =========================================================
    # 2. Semantic Feature Projection
    #
    # [B, im_chan, H, W]
    # ->
    # [B, cv_chan, H, W]
    # =========================================================
    feat = self.semantic(feat)

    feat = feat.unsqueeze(2)
    x = feat + cv

    # 小尺度：局部细节
    x3 = self.att3(x)
    # 中尺度
    x5 = self.att5(x)
    # 大尺度：更大范围上下文
    x7 = self.att7(x)

    x_ms = torch.cat([x3, x5, x7], dim=1)

    att = self.att_fusion(x_ms)

    att = torch.sigmoid(att)

    cv = att * feat + cv

    cv = self.agg(cv)

    return cv


class hourglass_fusion(nn.Module):
    def __init__(self, in_channels):
        super(hourglass_fusion, self).__init__()

        self.conv1 = nn.Sequential(
            BasicConv(
                in_channels,
                in_channels * 2,
                is_3d=True,
                bn=True,
                relu=True,
                kernel_size=3,
                padding=1,
                stride=2,
                dilation=1,
            ),
            BasicConv(
                in_channels * 2,
                in_channels * 2,
                is_3d=True,
                bn=True,
                relu=True,
                kernel_size=3,
                padding=1,
                stride=1,
                dilation=1,
            ),
        )

        self.conv2 = nn.Sequential(
            BasicConv(
                in_channels * 2,
                in_channels * 4,
                is_3d=True,
                bn=True,
                relu=True,
                kernel_size=3,
                padding=1,
                stride=2,
                dilation=1,
            ),
            BasicConv(
                in_channels * 4,
                in_channels * 4,
                is_3d=True,
                bn=True,
                relu=True,
                kernel_size=3,
                padding=1,
                stride=1,
                dilation=1,
            ),
        )

        self.conv3 = nn.Sequential(
            BasicConv(
                in_channels * 4,
                in_channels * 6,
                is_3d=True,
                bn=True,
                relu=True,
                kernel_size=3,
                padding=1,
                stride=2,
                dilation=1,
            ),
            BasicConv(
                in_channels * 6,
                in_channels * 6,
                is_3d=True,
                bn=True,
                relu=True,
                kernel_size=3,
                padding=1,
                stride=1,
                dilation=1,
            ),
        )

        self.conv3_up = BasicConv(
            in_channels * 6,
            in_channels * 4,
            deconv=True,
            is_3d=True,
            bn=True,
            relu=True,
            kernel_size=(4, 4, 4),
            padding=(1, 1, 1),
            stride=(2, 2, 2),
        )

        self.conv2_up = BasicConv(
            in_channels * 4,
            in_channels * 2,
            deconv=True,
            is_3d=True,
            bn=True,
            relu=True,
            kernel_size=(4, 4, 4),
            padding=(1, 1, 1),
            stride=(2, 2, 2),
        )

        self.conv1_up = BasicConv(
            in_channels * 2,
            1,
            deconv=True,
            is_3d=True,
            bn=False,
            relu=False,
            kernel_size=(4, 4, 4),
            padding=(1, 1, 1),
            stride=(2, 2, 2),
        )

        self.agg_0 = nn.Sequential(
            BasicConv(in_channels * 8, in_channels * 4, is_3d=True, kernel_size=1, padding=0, stride=1),
            BasicConv(in_channels * 4, in_channels * 4, is_3d=True, kernel_size=3, padding=1, stride=1),
            BasicConv(in_channels * 4, in_channels * 4, is_3d=True, kernel_size=3, padding=1, stride=1),
        )

        self.agg_1 = nn.Sequential(
            BasicConv(in_channels * 4, in_channels * 2, is_3d=True, kernel_size=1, padding=0, stride=1),
            BasicConv(in_channels * 2, in_channels * 2, is_3d=True, kernel_size=3, padding=1, stride=1),
            BasicConv(in_channels * 2, in_channels * 2, is_3d=True, kernel_size=3, padding=1, stride=1),
        )

        self.CGF_32 = Context_Geometry_Fusion(in_channels * 6, 160)
        self.CGF_16 = Context_Geometry_Fusion(in_channels * 4, 192)
        self.CGF_8 = Context_Geometry_Fusion(in_channels * 2, 64)

    def forward(self, x, imgs):
        conv1 = self.conv1(x)
        conv2 = self.conv2(conv1)
        conv3 = self.conv3(conv2)

        conv3 = self.CGF_32(conv3, imgs[3])
        conv3_up = self.conv3_up(conv3)

        conv2 = torch.cat((conv3_up, conv2), dim=1)
        conv2 = self.agg_0(conv2)

        conv2 = self.CGF_16(conv2, imgs[2])
        conv2_up = self.conv2_up(conv2)

        conv1 = torch.cat((conv2_up, conv1), dim=1)
        conv1 = self.agg_1(conv1)

        conv1 = self.CGF_8(conv1, imgs[1])
        conv = self.conv1_up(conv1)

        return conv


# -----------------------------------------------------------------------------
# FGEAR
# -----------------------------------------------------------------------------


def _init_2d_module(module):
    if isinstance(module, (nn.Conv2d, nn.ConvTranspose2d)):
        nn.init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='relu')
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.BatchNorm2d):
        nn.init.ones_(module.weight)
        nn.init.zeros_(module.bias)


class ConvBNReLU2d(nn.Sequential):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1, groups=1):
        super().__init__(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                groups=groups,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )


class DoubleConv2d(nn.Sequential):
    def __init__(self, in_channels, out_channels):
        super().__init__(
            ConvBNReLU2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1),
            ConvBNReLU2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1),
        )


class CSDF(nn.Module):
    """CSDF in FGEAR.

    quarter_feature: semantic feature at 1/4 resolution, 96 channels in this CGI-Stereo.
    half_feature: bypass/high-frequency feature at 1/2 resolution, 32 channels (stem_2x).
    """

    def __init__(self, quarter_channels=96, half_channels=32, hidden_channels=32, out_channels=32):
        super().__init__()
        if out_channels % 2 != 0:
            raise ValueError('out_channels must be even because two deconvolution branches are concatenated.')

        self.quarter_to_half = nn.Sequential(
            nn.ConvTranspose2d(
                quarter_channels,
                hidden_channels,
                kernel_size=4,
                stride=2,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU(inplace=True),
        )

        self.half_fusion = DoubleConv2d(hidden_channels + half_channels, hidden_channels)

        branch_channels = out_channels // 2
        self.up_kernel4 = nn.Sequential(
            nn.ConvTranspose2d(
                hidden_channels,
                branch_channels,
                kernel_size=4,
                stride=2,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(branch_channels),
            nn.ReLU(inplace=True),
        )
        self.up_kernel6 = nn.Sequential(
            nn.ConvTranspose2d(
                hidden_channels,
                branch_channels,
                kernel_size=6,
                stride=2,
                padding=2,
                bias=False,
            ),
            nn.BatchNorm2d(branch_channels),
            nn.ReLU(inplace=True),
        )
        self.output_fusion = ConvBNReLU2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1)

    def forward(self, quarter_feature, half_feature, output_size):
        semantic_half = self.quarter_to_half(quarter_feature)
        if semantic_half.shape[-2:] != half_feature.shape[-2:]:
            semantic_half = F.interpolate(
                semantic_half,
                size=half_feature.shape[-2:],
                mode='bilinear',
                align_corners=False,
            )

        fused_half = self.half_fusion(torch.cat([semantic_half, half_feature], dim=1))
        high_frequency_4 = self.up_kernel4(fused_half)
        high_frequency_6 = self.up_kernel6(fused_half)

        if high_frequency_4.shape[-2:] != output_size:
            high_frequency_4 = F.interpolate(
                high_frequency_4,
                size=output_size,
                mode='bilinear',
                align_corners=False,
            )
        if high_frequency_6.shape[-2:] != output_size:
            high_frequency_6 = F.interpolate(
                high_frequency_6,
                size=output_size,
                mode='bilinear',
                align_corners=False,
            )

        return self.output_fusion(torch.cat([high_frequency_4, high_frequency_6], dim=1))


class CSA(nn.Module):
    """ channel attention +  spatial attention."""

    def __init__(self, channels, reduction=8):
        super().__init__()
        hidden_channels = max(channels // reduction, 4)

        self.channel_attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, hidden_channels, kernel_size=1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

        self.spatial_pre = ConvBNReLU2d(channels, channels, kernel_size=1, stride=1, padding=0)
        self.strip_horizontal = ConvBNReLU2d(
            channels,
            channels,
            kernel_size=(1, 3),
            stride=1,
            padding=(0, 1),
            groups=channels,
        )
        self.strip_vertical = ConvBNReLU2d(
            channels,
            channels,
            kernel_size=(3, 1),
            stride=1,
            padding=(1, 0),
            groups=channels,
        )
        self.spatial_attention = nn.Sequential(
            nn.Conv2d(channels, 1, kernel_size=1, stride=1, padding=0, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, x):
        # Residual channel attention, matching the skip connection in the AG diagram.
        channel_weight = self.channel_attention(x)
        x_channel = x + x * channel_weight

        spatial_feature = self.spatial_pre(x_channel)
        spatial_feature = self.strip_horizontal(spatial_feature)
        spatial_feature = self.strip_vertical(spatial_feature)
        spatial_weight = self.spatial_attention(spatial_feature)

        # Residual spatial attention.
        return x_channel + x_channel * spatial_weight


class ResidualUNet2d(nn.Module):
    """One four-level U-Net used by the cascaded refinement network."""

    def __init__(self, channels=24):
        super().__init__()
        c0 = channels
        c1 = channels + 8
        c2 = channels * 2
        c3 = channels * 3
        c4 = channels * 4

        self.enc0 = DoubleConv2d(c0, c0)
        self.down1 = nn.Sequential(ConvBNReLU2d(c0, c1, kernel_size=3, stride=2, padding=1), DoubleConv2d(c1, c1))
        self.down2 = nn.Sequential(ConvBNReLU2d(c1, c2, kernel_size=3, stride=2, padding=1), DoubleConv2d(c2, c2))
        self.down3 = nn.Sequential(ConvBNReLU2d(c2, c3, kernel_size=3, stride=2, padding=1), DoubleConv2d(c3, c3))
        self.down4 = nn.Sequential(ConvBNReLU2d(c3, c4, kernel_size=3, stride=2, padding=1), DoubleConv2d(c4, c4))

        self.up3 = nn.ConvTranspose2d(c4, c3, kernel_size=4, stride=2, padding=1, bias=False)
        self.dec3 = DoubleConv2d(c3 + c3, c3)
        self.up2 = nn.ConvTranspose2d(c3, c2, kernel_size=4, stride=2, padding=1, bias=False)
        self.dec2 = DoubleConv2d(c2 + c2, c2)
        self.up1 = nn.ConvTranspose2d(c2, c1, kernel_size=4, stride=2, padding=1, bias=False)
        self.dec1 = DoubleConv2d(c1 + c1, c1)
        self.up0 = nn.ConvTranspose2d(c1, c0, kernel_size=4, stride=2, padding=1, bias=False)
        self.dec0 = DoubleConv2d(c0 + c0, c0)

        self.output = nn.Conv2d(c0, c0, kernel_size=3, stride=1, padding=1, bias=False)

    @staticmethod
    def _resize_like(x, reference):
        if x.shape[-2:] != reference.shape[-2:]:
            x = F.interpolate(x, size=reference.shape[-2:], mode='bilinear', align_corners=False)
        return x

    def forward(self, x):
        residual = x
        e0 = self.enc0(x)
        e1 = self.down1(e0)
        e2 = self.down2(e1)
        e3 = self.down3(e2)
        e4 = self.down4(e3)

        d3 = self._resize_like(self.up3(e4), e3)
        d3 = self.dec3(torch.cat([d3, e3], dim=1))
        d2 = self._resize_like(self.up2(d3), e2)
        d2 = self.dec2(torch.cat([d2, e2], dim=1))
        d1 = self._resize_like(self.up1(d2), e1)
        d1 = self.dec1(torch.cat([d1, e1], dim=1))
        d0 = self._resize_like(self.up0(d1), e0)
        d0 = self.dec0(torch.cat([d0, e0], dim=1))

        return residual + self.output(d0)


class FGEAR(nn.Module):
    """

    Input:
        initial_disp: [B,1,H,W], full-resolution disparity in pixel units.
        left/right:   [B,3,H,W].
        quarter_feature: [B,96,H/4,W/4].
        half_feature:    [B,32,H/2,W/2].
    Output:
        refined_disp: [B,1,H,W].
    """

    def __init__(
        self,
        quarter_channels=96,
        half_channels=32,
        hsf_channels=32,
        refine_channels=24,
        num_unets=2,
    ):
        super().__init__()
        if num_unets < 1:
            raise ValueError('num_unets must be at least 1.')

        self.hsf = CSDF(
            quarter_channels=quarter_channels,
            half_channels=half_channels,
            hidden_channels=32,
            out_channels=hsf_channels,
        )

        # d0(1) + left image(3) + reconstruction error(3) + HSF
        fused_channels = 1 + 3 + 3 + hsf_channels
        self.guide = CSA(fused_channels, reduction=8)
        self.input_projection = DoubleConv2d(fused_channels, refine_channels)
        self.cascaded_unet = nn.Sequential(*[ResidualUNet2d(refine_channels) for _ in range(num_unets)])
        self.residual_head = nn.Sequential(
            ConvBNReLU2d(refine_channels, refine_channels, kernel_size=3, stride=1, padding=1),
            nn.Conv2d(refine_channels, 1, kernel_size=3, stride=1, padding=1, bias=True),
        )

        self.apply(_init_2d_module)

        # Keep the initial residual close to zero while retaining a small
        # gradient path into the preceding GEEP layers from the first iteration.
        nn.init.normal_(self.residual_head[-1].weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.residual_head[-1].bias)

    @staticmethod
    def warp_right_to_left(right, disparity):
        """Backward-warp the right image to the left view using x_right = x_left - disparity."""
        if disparity.dim() == 3:
            disparity = disparity.unsqueeze(1)
        if disparity.dim() != 4 or disparity.shape[1] != 1:
            raise ValueError(f'disparity must have shape [B,1,H,W] or [B,H,W], got {tuple(disparity.shape)}')

        batch, _, height, width = right.shape
        if disparity.shape[-2:] != (height, width):
            old_width = disparity.shape[-1]
            disparity = F.interpolate(disparity, size=(height, width), mode='bilinear', align_corners=True)
            disparity = disparity * (float(width) / float(old_width))

        y = torch.linspace(-1.0, 1.0, height, device=right.device, dtype=right.dtype)
        x = torch.linspace(-1.0, 1.0, width, device=right.device, dtype=right.dtype)
        grid_y, grid_x = torch.meshgrid(y, x, indexing='ij')
        base_grid = torch.stack((grid_x, grid_y), dim=-1).unsqueeze(0).expand(batch, -1, -1, -1).clone()

        if width > 1:
            disparity_normalized = 2.0 * disparity[:, 0] / float(width - 1)
        else:
            disparity_normalized = torch.zeros_like(disparity[:, 0])
        base_grid[..., 0] = base_grid[..., 0] - disparity_normalized

        return F.grid_sample(
            right,
            base_grid,
            mode='bilinear',
            padding_mode='border',
            align_corners=True,
        )

    def forward(self, initial_disp, left, right, quarter_feature, half_feature):
        if initial_disp.dim() == 3:
            initial_disp = initial_disp.unsqueeze(1)
        if initial_disp.shape[-2:] != left.shape[-2:]:
            old_width = initial_disp.shape[-1]
            initial_disp = F.interpolate(initial_disp, size=left.shape[-2:], mode='bilinear', align_corners=True)
            initial_disp = initial_disp * (float(left.shape[-1]) / float(old_width))

        warped_right = self.warp_right_to_left(right, initial_disp)
        reconstruction_error = warped_right - left

        hsf = self.hsf(
            quarter_feature=quarter_feature,
            half_feature=half_feature,
            output_size=left.shape[-2:],
        )

        fused = torch.cat([initial_disp, left, reconstruction_error, hsf], dim=1)
        guided = self.guide(fused)
        refinement_feature = self.input_projection(guided)
        refinement_feature = self.cascaded_unet(refinement_feature)
        residual_disp = self.residual_head(refinement_feature)

        return initial_disp + residual_disp


class CAMS_FGEAR(nn.Module):
    def __init__(self, maxdisp, use_geep=True, geep_num_unets=2, geep_channels=16):
        super(CAMS_FGEAR, self).__init__()
        self.maxdisp = maxdisp
        self.use_geep = use_geep
        self.feature = Feature()
        self.feature_up = FeatUp()

        self.stem_2 = nn.Sequential(
            BasicConv(3, 32, kernel_size=3, stride=2, padding=1),
            nn.Conv2d(32, 32, 3, 1, 1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(),
        )
        self.stem_4 = nn.Sequential(
            BasicConv(32, 48, kernel_size=3, stride=2, padding=1),
            nn.Conv2d(48, 48, 3, 1, 1, bias=False),
            nn.BatchNorm2d(48),
            nn.ReLU(),
        )

        self.spx = nn.Sequential(nn.ConvTranspose2d(2 * 32, 9, kernel_size=4, stride=2, padding=1))
        self.spx_2 = Conv2x(32, 32, True)
        self.spx_4 = nn.Sequential(
            BasicConv(96, 32, kernel_size=3, stride=1, padding=1),
            nn.Conv2d(32, 32, 3, 1, 1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(),
        )

        self.conv = BasicConv(96, 48, kernel_size=3, padding=1, stride=1)
        self.desc = nn.Conv2d(48, 48, kernel_size=1, padding=0, stride=1)
        self.semantic = nn.Sequential(
            BasicConv(96, 32, kernel_size=3, stride=1, padding=1),
            nn.Conv2d(32, 8, kernel_size=1, padding=0, stride=1, bias=False),
        )
        self.agg = BasicConv(8, 8, is_3d=True, kernel_size=(1, 5, 5), padding=(0, 2, 2), stride=1)
        self.hourglass_fusion = hourglass_fusion(8)
        self.corr_stem = BasicConv(1, 8, is_3d=True, kernel_size=3, stride=1, padding=1)

        if self.use_geep:
            self.geep = FGEAR(
                quarter_channels=96,
                half_channels=32,
                hsf_channels=32,
                refine_channels=geep_channels,
                num_unets=geep_num_unets,
            )

    def forward(self, left, right):
        features_left = self.feature(left)
        features_right = self.feature(right)
        features_left, features_right = self.feature_up(features_left, features_right)

        stem_2x = self.stem_2(left)
        stem_4x = self.stem_4(stem_2x)
        stem_2y = self.stem_2(right)
        stem_4y = self.stem_4(stem_2y)

        features_left[0] = torch.cat((features_left[0], stem_4x), dim=1)
        features_right[0] = torch.cat((features_right[0], stem_4y), dim=1)

        match_left = self.desc(self.conv(features_left[0]))
        match_right = self.desc(self.conv(features_right[0]))

        corr_volume = build_norm_correlation_volume(match_left, match_right, self.maxdisp // 4)
        corr_volume = self.corr_stem(corr_volume)
        feat_volume = self.semantic(features_left[0]).unsqueeze(2)
        volume = self.agg(feat_volume * corr_volume)
        cost = self.hourglass_fusion(volume, features_left)

        xspx = self.spx_4(features_left[0])
        xspx = self.spx_2(xspx, stem_2x)
        spx_pred = self.spx(xspx)
        spx_pred = F.softmax(spx_pred, dim=1)

        disp_samples = torch.arange(0, self.maxdisp // 4, dtype=cost.dtype, device=cost.device)
        disp_samples = disp_samples.view(1, self.maxdisp // 4, 1, 1).repeat(
            cost.shape[0], 1, cost.shape[3], cost.shape[4]
        )
        pred_quarter = regression_topk(cost.squeeze(1), disp_samples, 2)
        pred_up = context_upsample(pred_quarter, spx_pred)

        # context_upsample only restores spatial resolution; multiply by 4 to
        # convert quarter-resolution disparity units to full-resolution pixels.
        initial_disp = pred_up * 4.0

        if self.use_geep:
            refined_disp = self.geep(
                initial_disp=initial_disp,
                left=left,
                right=right,
                quarter_feature=features_left[0],
                half_feature=stem_2x,
            )
            if refined_disp.dim() == 4 and refined_disp.shape[1] == 1:
                refined_disp = refined_disp.squeeze(1)
        else:
            refined_disp = initial_disp.squeeze(1) if initial_disp.dim() == 4 else initial_disp

        # Keep the original two-output training interface:
        #   output[0]: full-resolution final disparity (now GEEP-refined)
        #   output[1]: quarter-resolution initial disparity, expressed in full-res pixel units
        if self.training:
            return [refined_disp, pred_quarter.squeeze(1) * 4.0]

        return [refined_disp]
