import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
from safetensors.torch import load_file

class CoordConv(nn.Module):
    """增加坐标信息感知的卷积层"""
    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1, stride=1):
        super().__init__()
        self.conv = nn.Conv2d(in_channels + 2, out_channels, kernel_size, padding=padding, stride=stride)

    def forward(self, x):
        b, c, h, w = x.size()
        y_range = torch.linspace(-1, 1, h, device=x.device)
        x_range = torch.linspace(-1, 1, w, device=x.device)
        grid_y, grid_x = torch.meshgrid(y_range, x_range, indexing='ij')
        grid_x = grid_x.expand(b, 1, h, w)
        grid_y = grid_y.expand(b, 1, h, w)
        return self.conv(torch.cat([x, grid_x, grid_y], dim=1))


class DSNT(nn.Module):
    """Differentiable Spatial to Numerical Transform (热力图转坐标期望)"""
    def forward(self, heatmaps):
        B, K, H, W = heatmaps.shape
        heatmaps = F.softmax(heatmaps.view(B, K, -1) * 10, dim=-1).view(B, K, H, W)
        y_range = torch.linspace(-1, 1, H, device=heatmaps.device)
        x_range = torch.linspace(-1, 1, W, device=heatmaps.device)
        grid_y, grid_x = torch.meshgrid(y_range, x_range, indexing='ij')
        pred_x = torch.sum(heatmaps * grid_x, dim=(2, 3))
        pred_y = torch.sum(heatmaps * grid_y, dim=(2, 3))
        return torch.stack([pred_x, pred_y], dim=-1)


class KneePoseModel(nn.Module):
    # 👇 拥有双开关控制的完全体模型
    def __init__(self, num_kpts=10, use_coordconv=True, use_dsnt=True):
        super().__init__()
        
        self.use_coordconv = use_coordconv
        self.use_dsnt = use_dsnt
        
        # 1. 创建骨架 (不传 checkpoint_path，避免自动加载报错)
        self.backbone = timm.create_model('hrnet_w32', pretrained=False, features_only=True)
        
        # 2. 判断是否使用 CoordConv 替换首层
        if self.use_coordconv:
            original_layer = self.backbone.conv1
            self.backbone.conv1 = CoordConv(3, original_layer.out_channels, 
                                            kernel_size=original_layer.kernel_size,
                                            stride=original_layer.stride,
                                            padding=original_layer.padding)
            # print("✨ [模型结构] 采用创新层：已启用 CoordConv 替换输入首层")
        else:
            # print("✨ [模型结构] 消融实验：使用 HRNet 原始的 Vanilla Conv2d 提取特征")
            pass

        # 3. 生成预测头
        last_channel = self.backbone.feature_info[-1]['num_chs']
        self.heatmap_head = nn.Conv2d(last_channel, num_kpts, kernel_size=1)
        self.dsnt = DSNT()

    def forward(self, x):
        features = self.backbone(x)
        heatmaps = self.heatmap_head(features[-1])
        
        # 4. 判断是否使用 DSNT 积分坐标
        if self.use_dsnt:
            # 创新：返回端到端的 (x, y) 坐标，配合 WingLoss 训练
            return self.dsnt(heatmaps)
        else:
            # 原版：直接返回 Heatmaps 热力图，配合 高斯MSELoss 训练
            return heatmaps