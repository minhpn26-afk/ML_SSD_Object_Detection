from typing import List, Tuple
import torch
from PIL import Image


def cxcy_to_xyxy(boxes: torch.Tensor) -> torch.Tensor:
    return torch.cat(
        [boxes[..., :2] - 0.5 * boxes[..., 2:], boxes[..., :2] + 0.5 * boxes[..., 2:]],
        dim=-1,
    )


def xyxy_to_cxcy(boxes: torch.Tensor) -> torch.Tensor:
    return torch.cat(
        [0.5 * (boxes[..., :2] + boxes[..., 2:]), boxes[..., 2:] - boxes[..., :2]],
        dim=-1,
    )


def encode_boxes(
    gt_cxcy: torch.Tensor,
    priors_cxcy: torch.Tensor,
    variances: Tuple[float, float] = (0.1, 0.2),
) -> torch.Tensor:
    g_cxcy = (gt_cxcy[..., :2] - priors_cxcy[..., :2]) / (variances[0] * priors_cxcy[..., 2:])
    g_wh = torch.log(torch.clamp(gt_cxcy[..., 2:] / priors_cxcy[..., 2:], min=1e-6)) / variances[1]
    return torch.cat([g_cxcy, g_wh], dim=-1)


def decode_boxes(
    loc_offsets: torch.Tensor,
    priors_cxcy: torch.Tensor,
    variances: Tuple[float, float] = (0.1, 0.2),
) -> torch.Tensor:
    cxcy = priors_cxcy[..., :2] + loc_offsets[..., :2] * variances[0] * priors_cxcy[..., 2:]
    wh = priors_cxcy[..., 2:] * torch.exp(torch.clamp(loc_offsets[..., 2:] * variances[1], max=10.0))
    return cxcy_to_xyxy(torch.cat([cxcy, wh], dim=-1))


def compute_iou(boxes_a: torch.Tensor, boxes_b: torch.Tensor) -> torch.Tensor:
    n, m = boxes_a.size(0), boxes_b.size(0)
    max_xy = torch.min(
        boxes_a[:, 2:].unsqueeze(1).expand(n, m, 2),
        boxes_b[:, 2:].unsqueeze(0).expand(n, m, 2),
    )
    min_xy = torch.max(
        boxes_a[:, :2].unsqueeze(1).expand(n, m, 2),
        boxes_b[:, :2].unsqueeze(0).expand(n, m, 2),
    )
    inter = torch.clamp(max_xy - min_xy, min=0.0)
    inter_area = inter[:, :, 0] * inter[:, :, 1]

    area_a = ((boxes_a[:, 2] - boxes_a[:, 0]) * (boxes_a[:, 3] - boxes_a[:, 1])).unsqueeze(1)
    area_b = ((boxes_b[:, 2] - boxes_b[:, 0]) * (boxes_b[:, 3] - boxes_b[:, 1])).unsqueeze(0)
    union = area_a + area_b - inter_area
    return inter_area / torch.clamp(union, min=1e-6)


def nms_boxes(boxes: torch.Tensor, scores: torch.Tensor, iou_threshold: float = 0.45) -> torch.Tensor:
    try:
        from torchvision.ops import nms
        return nms(boxes, scores, iou_threshold)
    except Exception:
        if boxes.numel() == 0:
            return torch.empty((0,), dtype=torch.long, device=boxes.device)
        order = scores.argsort(descending=True)
        keep: List[int] = []
        while order.numel() > 0:
            i = int(order[0].item())
            keep.append(i)
            if order.numel() == 1:
                break
            ious = compute_iou(boxes[i].unsqueeze(0), boxes[order[1:]]).squeeze(0)
            order = order[1:][ious <= iou_threshold]
        return torch.tensor(keep, dtype=torch.long, device=boxes.device)


def preprocess_image(image_path: str, size: Tuple[int, int] = (300, 300)) -> torch.Tensor:
    img = Image.open(image_path).convert("RGB").resize(size)
    raw = bytearray(img.tobytes())
    arr = torch.frombuffer(raw, dtype=torch.uint8).view(size[1], size[0], 3)
    tensor = arr.permute(2, 0, 1).float() / 255.0
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    return ((tensor - mean) / std).unsqueeze(0)
