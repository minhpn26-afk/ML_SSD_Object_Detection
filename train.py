import argparse
from typing import List, Tuple
import torch

from src import SKSSD300, SSDLoss


def train_one_epoch(
    model: SKSSD300,
    criterion: SSDLoss,
    optimizer: torch.optim.Optimizer,
    dataloader: List[Tuple[torch.Tensor, List[torch.Tensor], List[torch.Tensor]]],
    device: torch.device,
) -> float:
    model.train()
    total_loss = 0.0
    for images, gt_boxes, gt_labels in dataloader:
        images = images.to(device)
        optimizer.zero_grad()
        pred_locs, pred_confs = model(images)
        loss = criterion(pred_locs, pred_confs, gt_boxes, gt_labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
        optimizer.step()
        total_loss += float(loss.item())
    return total_loss / max(len(dataloader), 1)


def run_demo(n_classes: int = 20) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SKSSD300(n_classes=n_classes).to(device)
    criterion = SSDLoss(model.priors).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=1e-3, momentum=0.9, weight_decay=5e-4)

    dummy_images = torch.randn(2, 3, 300, 300, device=device)
    dummy_boxes = [
        torch.tensor([[0.15, 0.20, 0.55, 0.65], [0.60, 0.50, 0.90, 0.85]]),
        torch.tensor([[0.25, 0.30, 0.70, 0.80]]),
    ]
    dummy_labels = [
        torch.tensor([1, 7], dtype=torch.long),
        torch.tensor([15], dtype=torch.long),
    ]

    loss_val = train_one_epoch(model, criterion, optimizer, [(dummy_images, dummy_boxes, dummy_labels)], device)
    print(f"[TRAIN] 1 step loss = {loss_val:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train SK-SSD300")
    parser.add_argument("--demo", action="store_true", help="Chạy kiểm thử với dữ liệu mẫu")
    parser.add_argument("--n-classes", type=int, default=20)
    args = parser.parse_args()
    run_demo(n_classes=args.n_classes)
