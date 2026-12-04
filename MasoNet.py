import torch
import torch.nn as nn
from resnet18 import Resnet18
from timm.layers import DropPath, trunc_normal_
from timm.models import register_model
from torchinfo import summary
from thop import profile, clever_format

model_urls = {
    "starnet_s1": "https://github.com/ma-xu/Rewrite-the-Stars/releases/download/checkpoints_v1/starnet_s1.pth.tar",
    "starnet_s2": "https://github.com/ma-xu/Rewrite-the-Stars/releases/download/checkpoints_v1/starnet_s2.pth.tar",
    "starnet_s3": "https://github.com/ma-xu/Rewrite-the-Stars/releases/download/checkpoints_v1/starnet_s3.pth.tar",
    "starnet_s4": "https://github.com/ma-xu/Rewrite-the-Stars/releases/download/checkpoints_v1/starnet_s4.pth.tar",
}

class ConvBN(torch.nn.Sequential):
    def __init__(self, in_planes, out_planes, kernel_size=1, stride=1, padding=0, dilation=1, groups=1, with_bn=True):
        super().__init__()
        self.add_module('conv', torch.nn.Conv2d(in_planes, out_planes, kernel_size, stride, padding, dilation, groups))
        if with_bn:
            self.add_module('bn', torch.nn.BatchNorm2d(out_planes))
            torch.nn.init.constant_(self.bn.weight, 1)
            torch.nn.init.constant_(self.bn.bias, 0)

class Conv_block(nn.Module):
    def __init__(self, in_channel=1, out_channel=1, kernel_size=3, stride=1, padding=1, init_weight=True):
        super(Conv_block, self).__init__()
        self.conv = nn.Conv2d(in_channel, out_channel, kernel_size=kernel_size, stride=stride, padding=padding)
        self.bn = nn.BatchNorm2d(out_channel)
        self.relu = nn.ReLU(inplace=True)
        if init_weight is True:
            self._initialize_weight()

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        return x

    def _initialize_weight(self):
        for m in self.children():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, a=0)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

class Up_sampling(nn.Module):
    def __init__(self, in_channel=1, factor=2, init_weight=True):
        super(Up_sampling, self).__init__()
        out_channel = in_channel * factor
        self.conv = nn.Conv2d(in_channel, out_channel, kernel_size=1, stride=1, padding=0)
        self.up = nn.PixelShuffle(factor)
        if init_weight is True:
            self._initialize_weight()

    def forward(self, x):
        x = self.conv(x)
        x = self.up(x)
        return x

    def _initialize_weight(self):
        nn.init.xavier_normal_(self.conv.weight, gain=1.)

def channel_shuffle(x, groups):
    batchsize, num_channels, height, width = x.data.size()
    channels_per_group = num_channels // groups
    x = x.view(batchsize, groups,
               channels_per_group, height, width)
    x = torch.transpose(x, 1, 2).contiguous()
    x = x.view(batchsize, -1, height, width)
    return x

class Block(nn.Module):
    def __init__(self, dim, mlp_ratio=3, drop_path=0.):
        super().__init__()
        self.dwconv = ConvBN(dim, dim, 7, 1, (7 - 1) // 2, groups=dim, with_bn=True)
        self.f1 = ConvBN(dim, mlp_ratio * dim, 1, with_bn=False)
        self.f2 = ConvBN(dim, mlp_ratio * dim, 1, with_bn=False)
        self.g = ConvBN(mlp_ratio * dim, dim, 1, with_bn=True)
        self.dwconv2 = ConvBN(dim, dim, 7, 1, (7 - 1) // 2, groups=dim, with_bn=False)
        self.act = nn.ReLU6()
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()

    def forward(self, x):
        input = x
        x = self.dwconv(x)
        x1, x2 = self.f1(x), self.f2(x)
        x = self.act(x1) * x2
        x = channel_shuffle(x, 3)  # Channel Shuffle
        x = self.dwconv2(self.g(x))
        x = input + self.drop_path(x)
        return x


class Attention_Block(nn.Module):
    def __init__(self, init_weight=True):
        super(Attention_Block, self).__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size=7, stride=1, padding=3)
        self.sigmoid = nn.Sigmoid()
        if init_weight is True:
            self._initialize_weight()

    def forward(self, x):
        feature = x
        avg = torch.mean(x, dim=1, keepdim=True)
        max, _ = torch.max(x, dim=1, keepdim=True)
        x = torch.cat((avg, max), dim=1)
        x = self.conv(x)
        x = self.sigmoid(x)
        x = torch.mul(feature, x)
        return x

    def _initialize_weight(self):
        for m in self.children():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, a=1)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)


class MultiScaleAttentionFusionPath(nn.Module):
    def __init__(self, in_channel=1, out_channel=256, n_filter=64, init_weight=True):
        super(MultiScaleAttentionFusionPath, self).__init__()
        self.resnet18 = Resnet18(in_channel=in_channel, out_channel=out_channel)
        self.atten = Attention_Block(init_weight=init_weight)
        self.conv = Conv_block(in_channel=out_channel, out_channel=2 * n_filter, kernel_size=3, stride=1, padding=1, init_weight=init_weight)
        self.up1 = Up_sampling(in_channel=out_channel, factor=2, init_weight=init_weight)

        self.downsample1 = nn.Sequential(
            nn.Conv2d(out_channel, out_channel, kernel_size=3, stride=2,
                      padding=1, groups=out_channel, bias=False),
            nn.Conv2d(out_channel, out_channel, kernel_size=1, bias=False)
        )

        self.downsample2 = nn.Sequential(
            nn.Conv2d(128, 128, kernel_size=3, stride=2,
                      padding=1, groups=128, bias=False),
            nn.Conv2d(128, 128, kernel_size=1, bias=False),
            nn.Conv2d(128, 256, kernel_size=3, stride=2,
                      padding=1, groups=128, bias=False),
            nn.Conv2d(256, 256, kernel_size=1, bias=False)
        )

    def forward(self, x):
        _, feat8, feat16 = self.resnet18(x)
        feat16 = self.downsample1(feat16)
        feat16 = self.atten(feat16)
        feat8 = self.downsample2(feat8)
        feat32 = self.atten(feat8) + feat16
        out = self.conv(feat32)
        return out

class MasoNet(nn.Module):
    def __init__(self, base_dim=24, depths=[2, 2, 8, 3], mlp_ratio=2, drop_path_rate=0.0, num_classes=1000, attn_path_out_ch=32, **kwargs):
        super().__init__()
        self.num_classes = num_classes
        self.in_channel = 32
        self.tp = MultiScaleAttentionFusionPath(in_channel=3, n_filter=16, init_weight=True)
        self.stem = nn.Sequential(ConvBN(3, self.in_channel, kernel_size=3, stride=2, padding=1), nn.ReLU6())
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]
        self.stages = nn.ModuleList()
        cur = 0
        for i_layer in range(len(depths)):
            embed_dim = base_dim * 2 ** i_layer
            down_sampler = ConvBN(self.in_channel, embed_dim, 3, 2, 1)
            self.in_channel = embed_dim
            blocks = [Block(self.in_channel, mlp_ratio, dpr[cur + i]) for i in range(depths[i_layer])]
            cur += depths[i_layer]
            self.stages.append(nn.Sequential(down_sampler, *blocks))

        star_final_ch = base_dim * (2 ** (len(depths)-1))
        concat_ch = attn_path_out_ch + star_final_ch
        self.norm = nn.BatchNorm2d(concat_ch)
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(p=0.5)
        self.head = nn.Linear(concat_ch, num_classes)
        self.apply(self._init_weights)

    def _init_weights(self, m):

        if isinstance(m, (nn.Linear, nn.Conv2d)):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, (nn.LayerNorm, nn.BatchNorm2d)):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def _check_output(self, module, input, output):
        if len(output.shape) != 4:
            raise ValueError(f"Expected 4D output, but got {output.shape}")

    def forward(self, x):
        tp = self.tp(x)
        x = self.stem(x)
        for stage in self.stages:
            x = stage(x)

        x = torch.cat((tp, x), dim=1)
        x = torch.flatten(self.avgpool(self.norm(x)), 1)
        x = self.dropout(x)
        return self.head(x)


if __name__ == "__main__":
    model = MasoNet(num_classes=4)
    inp = torch.randn(1, 3, 224, 224)
    out = model(inp)
    print(f"Input shape: {inp.shape}")
    print(f"Output shape: {out.shape}")
    print("\n===== torchinfo information =====")
    summary(model, input_size=(1, 3, 224, 224), depth=4, col_names=["input_size", "output_size", "num_params", "mult_adds"])
    macs, params = profile(model, inputs=(inp,), verbose=False)
    macs_fmt, params_fmt = clever_format([macs, params], "%.3f")
    print(f"\n===== thop profile =====")
    print(f"MACs(FLOPs): {macs_fmt}, Params: {params_fmt}")

