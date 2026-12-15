from typing import List
import torch
import torch.nn as nn
import torch.nn.functional as F

from .utils import compute_iou, cxcy_to_xyxy, encode_boxes, xyxy_to_cxcy


class SSDLoss(nn.Module):
    def __init__(
        self,
        priors_cxcy: torch.Tensor,
        iou_threshold: float = 0.5,
        neg_pos_ratio: int = 3,
        alpha: float = 1.0,
    ) -> None:
        super().__init__()
        self.register_buffer("priors_cxcy", priors_cxcy)
        self.register_buffer("priors_xyxy", cxcy_to_xyxy(priors_cxcy))
        self.iou_threshold = iou_threshold
        self.neg_pos_ratio = neg_pos_ratio
        self.alpha = alpha

    def forward(
        self,
        pred_locs: torch.Tensor,
        pred_confs: torch.Tensor,
        gt_boxes_list: List[torch.Tensor],
        gt_labels_list: List[torch.Tensor],
    ) -> torch.Tensor:
        batch_size = pred_locs.size(0)
        n_priors = self.priors_cxcy.size(0)
        n_classes = pred_confs.size(2)
        device = pred_locs.device

        true_locs = torch.zeros((batch_size, n_priors, 4), dtype=torch.float32, device=device)
        true_classes = torch.zeros((batch_size, n_priors), dtype=torch.long, device=device)

        for b in range(batch_size):
            gt_boxes = gt_boxes_list[b].to(device)
            gt_labels = gt_labels_list[b].to(device)
            if gt_boxes.numel() == 0:
                continue

            ious = compute_iou(gt_boxes, self.priors_xyxy)
            best_gt_iou, best_gt_idx = ious.max(dim=0)
            _, best_prior_idx = ious.max(dim=1)

            best_gt_iou.index_fill_(0, best_prior_idx, 2.0)
            for gt_i, prior_i in enumerate(best_prior_idx):
                best_gt_idx[prior_i] = gt_i

            matched_labels = gt_labels[best_gt_idx]
            matched_labels[best_gt_iou < self.iou_threshold] = 0
            true_classes[b] = matched_labels
            true_locs[b] = encode_boxes(xyxy_to_cxcy(gt_boxes[best_gt_idx]), self.priors_cxcy)

        positives = true_classes > 0
        n_positives = positives.sum(dim=1)

        loc_loss = (
            F.smooth_l1_loss(pred_locs[positives], true_locs[positives], reduction="sum")
            if positives.any()
            else torch.tensor(0.0, device=device)
        )

        conf_loss_all = F.cross_entropy(
            pred_confs.view(-1, n_classes), true_classes.view(-1), reduction="none"
        ).view(batch_size, n_priors)

        conf_loss_pos = conf_loss_all[positives].sum()
        conf_loss_neg_candidates = conf_loss_all.clone()
        conf_loss_neg_candidates[positives] = 0.0

        conf_loss_neg_sorted, _ = conf_loss_neg_candidates.sort(dim=1, descending=True)
        n_hard_neg = torch.clamp(self.neg_pos_ratio * n_positives, min=1, max=n_priors - 1)
        ranks = torch.arange(n_priors, device=device).unsqueeze(0).expand(batch_size, n_priors)
        hard_neg_mask = ranks < n_hard_neg.unsqueeze(1)
        conf_loss_neg = conf_loss_neg_sorted[hard_neg_mask].sum()

        total_pos = max(int(n_positives.sum().item()), 1)
        return (conf_loss_pos + conf_loss_neg + self.alpha * loc_loss) / total_pos
