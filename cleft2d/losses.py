"""Loss and evaluation metrics."""
import numpy as np
import torch
import torch.nn as nn


class DiceBCELoss(nn.Module):
   def __init__(self, w_dice=0.7, w_bce=0.3, pos_weight=5.0, smooth=1e-6):
        super().__init__()
        self.w_dice, self.w_bce, self.smooth = w_dice, w_bce, smooth
        self.register_buffer("pos_weight", torch.tensor([pos_weight]))

    def forward(self, logits, target):
        bce = nn.functional.binary_cross_entropy_with_logits(
            logits, target, pos_weight=self.pos_weight)
        p = torch.sigmoid(logits)
        inter = (p * target).sum()
        dice = 1 - (2 * inter + self.smooth) / (p.sum() + target.sum() + self.smooth)
        return self.w_dice * dice + self.w_bce * bce


def dice3d(pred, gt):
    pred, gt = pred.astype(bool), gt.astype(bool)
    s = pred.sum() + gt.sum()
    return 1.0 if s == 0 else 2.0 * np.logical_and(pred, gt).sum() / s
