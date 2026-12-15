import math
from typing import Dict, List, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from .sk_conv import SKResidualBlock
from .utils import decode_boxes, nms_boxes


class L2Normalization(nn.Module):
    def __init__(self, n_channels: int, gamma_init: float = 20.0) -> None:
        super().__init__()
        self.gamma = nn.Parameter(torch.full((1, n_channels, 1, 1), gamma_init))

    def forward(self, x: torch.Tensor, eps: float = 1e-10) -> torch.Tensor:
        norm = torch.sqrt(torch.sum(x * x, dim=1, keepdim=True) + eps)
        return self.gamma * (x / norm)


def generate_ssd300_priors(
    fmap_dims: Tuple[int, ...] = (38, 19, 10, 5, 3, 1),
    scales: Tuple[float, ...] = (0.1, 0.2, 0.37, 0.54, 0.71, 0.88, 1.05),
    aspect_ratios: Tuple[Tuple[float, ...], ...] = (
        (1.0, 2.0, 0.5),
        (1.0, 2.0, 0.5, 3.0, 1.0 / 3.0),
        (1.0, 2.0, 0.5, 3.0, 1.0 / 3.0),
        (1.0, 2.0, 0.5, 3.0, 1.0 / 3.0),
        (1.0, 2.0, 0.5),
        (1.0, 2.0, 0.5),
    ),
    clip: bool = True,
) -> torch.Tensor:
    priors: List[List[float]] = []
    for k, f_dim in enumerate(fmap_dims):
        s_k, s_next = scales[k], scales[k + 1]
        for i in range(f_dim):
            for j in range(f_dim):
                cx, cy = (j + 0.5) / f_dim, (i + 0.5) / f_dim
                for ar in aspect_ratios[k]:
                    if ar == 1.0:
                        priors.append([cx, cy, s_k, s_k])
                        s_prime = math.sqrt(s_k * s_next)
                        priors.append([cx, cy, s_prime, s_prime])
                    else:
                        priors.append([cx, cy, s_k * math.sqrt(ar), s_k / math.sqrt(ar)])
    t = torch.tensor(priors, dtype=torch.float32)
    if clip:
        t.clamp_(0.0, 1.0)
    return t


class SKSSD300(nn.Module):
    def __init__(self, n_classes: int = 20) -> None:
        super().__init__()
        self.n_classes = n_classes + 1

        self.conv1 = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, 3, padding=1), nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
        )
        self.conv3 = nn.Sequential(
            nn.Conv2d(128, 256, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, padding=1), nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2, ceil_mode=True),
        )
        self.conv4 = nn.Sequential(
            nn.Conv2d(256, 512, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, 3, padding=1), nn.ReLU(inplace=True),
        )
        self.sk_conv4_3 = SKResidualBlock(512, mid_channels=256)
        self.conv4_3_norm = L2Normalization(512, gamma_init=20.0)
        self.pool4 = nn.MaxPool2d(2, 2)

        self.conv5 = nn.Sequential(
            nn.Conv2d(512, 512, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, 3, padding=1), nn.ReLU(inplace=True),
            nn.MaxPool2d(3, stride=1, padding=1),
        )
        self.fc6 = nn.Sequential(
            nn.Conv2d(512, 1024, kernel_size=3, padding=6, dilation=6),
            nn.ReLU(inplace=True),
        )
        self.fc7 = nn.Sequential(
            nn.Conv2d(1024, 1024, kernel_size=1),
            nn.ReLU(inplace=True),
            SKResidualBlock(1024, mid_channels=256),
        )

        self.conv6 = nn.Sequential(
            nn.Conv2d(1024, 256, kernel_size=1), nn.ReLU(inplace=True),
            nn.Conv2d(256, 512, kernel_size=3, stride=2, padding=1), nn.ReLU(inplace=True),
            SKResidualBlock(512, mid_channels=256),
        )
        self.conv7 = nn.Sequential(
            nn.Conv2d(512, 128, kernel_size=1), nn.ReLU(inplace=True),
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1), nn.ReLU(inplace=True),
        )
        self.conv8 = nn.Sequential(
            nn.Conv2d(256, 128, kernel_size=1), nn.ReLU(inplace=True),
            nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=0), nn.ReLU(inplace=True),
        )
        self.conv9 = nn.Sequential(
            nn.Conv2d(256, 128, kernel_size=1), nn.ReLU(inplace=True),
            nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=0), nn.ReLU(inplace=True),
        )

        fmap_channels = [512, 1024, 512, 256, 256, 256]
        n_boxes = [4, 6, 6, 6, 4, 4]
        self.loc_heads = nn.ModuleList(
            [nn.Conv2d(c, nb * 4, kernel_size=3, padding=1) for c, nb in zip(fmap_channels, n_boxes)]
        )
        self.conf_heads = nn.ModuleList(
            [nn.Conv2d(c, nb * self.n_classes, kernel_size=3, padding=1) for c, nb in zip(fmap_channels, n_boxes)]
        )

        self.register_buffer("priors", generate_ssd300_priors())
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        b = x.size(0)
        x = self.conv3(self.conv2(self.conv1(x)))
        c4 = self.conv4(x)

        f1 = self.conv4_3_norm(self.sk_conv4_3(c4))
        f2 = self.fc7(self.fc6(self.conv5(self.pool4(c4))))
        f3 = self.conv6(f2)
        f4 = self.conv7(f3)
        f5 = self.conv8(f4)
        f6 = self.conv9(f5)

        locs, confs = [], []
        for feat, loc_h, conf_h in zip([f1, f2, f3, f4, f5, f6], self.loc_heads, self.conf_heads):
            locs.append(loc_h(feat).permute(0, 2, 3, 1).contiguous().view(b, -1, 4))
            confs.append(conf_h(feat).permute(0, 2, 3, 1).contiguous().view(b, -1, self.n_classes))
        return torch.cat(locs, dim=1), torch.cat(confs, dim=1)

    @torch.no_grad()
    def detect(
        self,
        images: torch.Tensor,
        conf_threshold: float = 0.35,
        iou_threshold: float = 0.45,
        top_k: int = 200,
    ) -> List[Dict[str, torch.Tensor]]:
        self.eval()
        locs, confs = self.forward(images)
        probs = F.softmax(confs, dim=-1)
        results: List[Dict[str, torch.Tensor]] = []

        for b in range(images.size(0)):
            decoded = decode_boxes(locs[b], self.priors).clamp(0.0, 1.0)
            img_boxes, img_labels, img_scores = [], [], []
            for cls_id in range(1, self.n_classes):
                scores = probs[b, :, cls_id]
                mask = scores > conf_threshold
                if not mask.any():
                    continue
                boxes_c, scores_c = decoded[mask], scores[mask]
                keep = nms_boxes(boxes_c, scores_c, iou_threshold=iou_threshold)
                img_boxes.append(boxes_c[keep])
                img_scores.append(scores_c[keep])
                img_labels.append(torch.full((keep.numel(),), cls_id, dtype=torch.long, device=images.device))

            if img_boxes:
                all_boxes = torch.cat(img_boxes, dim=0)
                all_scores = torch.cat(img_scores, dim=0)
                all_labels = torch.cat(img_labels, dim=0)
                if all_scores.numel() > top_k:
                    top_vals, top_idx = torch.topk(all_scores, k=top_k)
                    all_boxes, all_scores, all_labels = all_boxes[top_idx], top_vals, all_labels[top_idx]
            else:
                all_boxes = torch.empty((0, 4), device=images.device)
                all_scores = torch.empty((0,), device=images.device)
                all_labels = torch.empty((0,), dtype=torch.long, device=images.device)

            results.append({"boxes": all_boxes, "labels": all_labels, "scores": all_scores})
        return results
