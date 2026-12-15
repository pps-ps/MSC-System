import torch
import torch.nn as nn
import math

class WingLoss(nn.Module):
    def __init__(self, w=10.0, epsilon=2.0):
        super().__init__()
        self.w, self.epsilon = w, epsilon
        self.C = w * (1.0 - math.log(1.0 + w / epsilon))

    def forward(self, pred, target, target_weight):
        diff = (pred - target).abs() * 1024.0 # 放大误差
        mask = diff < self.w
        loss = torch.where(mask, self.w * torch.log(1.0 + diff / self.epsilon), diff - self.C)
        return (loss * target_weight).sum() / (target_weight.sum() + 1e-6)