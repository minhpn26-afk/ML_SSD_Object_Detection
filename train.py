import argparse
from pathlib import Path
from typing import Iterable, List, Tuple
import torch
from torch.utils.data import DataLoader

from src import SKSSD300, SSDLoss, VOCDetectionDataset, YOLODetectionDataset, ssd_collate_fn


def train_one_epoch(
    model: SKSSD300,
    criterion: SSDLoss,
    optimizer: torch.optim.Optimizer,
    dataloader: Iterable[Tuple[torch.Tensor, List[torch.Tensor], List[torch.Tensor]]],
    device: torch.device,
) -> float:
    model.train()
    total_loss = 0.0
    steps = 0
    for images, gt_boxes, gt_labels in dataloader:
        images = images.to(device)
        optimizer.zero_grad()
        pred_locs, pred_confs = model(images)
        loss = criterion(pred_locs, pred_confs, gt_boxes, gt_labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
        optimizer.step()
        total_loss += float(loss.item())
        steps += 1
    return total_loss / max(steps, 1)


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


def train_real(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    class_names = [c.strip() for c in args.classes.split(",") if c.strip()]

    if args.format == "voc":
        if not class_names:
            raise ValueError("Cần truyền --classes (ví dụ: --classes person,car,dog) khi dùng chuẩn VOC.")
        dataset = VOCDetectionDataset(args.data_dir, class_names=class_names, train=True)
        n_classes = len(class_names)
    else:
        dataset = YOLODetectionDataset(args.data_dir, train=True)
        n_classes = len(class_names) if class_names else args.n_classes

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        collate_fn=ssd_collate_fn,
    )

    model = SKSSD300(n_classes=n_classes).to(device)
    criterion = SSDLoss(model.priors).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.epochs, 1))

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    best_loss = float("inf")

    print(f"[INFO] Device: {device} | Samples: {len(dataset)} | Classes: {n_classes}")
    for epoch in range(1, args.epochs + 1):
        loss_val = train_one_epoch(model, criterion, optimizer, loader, device)
        scheduler.step()
        print(f"[EPOCH {epoch:03d}/{args.epochs:03d}] loss = {loss_val:.4f} | lr = {scheduler.get_last_lr()[0]:.6f}")

        torch.save(model.state_dict(), save_dir / "last.pth")
        if loss_val < best_loss:
            best_loss = loss_val
            torch.save(model.state_dict(), save_dir / "best.pth")

    print(f"[DONE] Đã lưu weights tại {save_dir / 'best.pth'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train SK-SSD300")
    parser.add_argument("--demo", action="store_true", help="Chạy kiểm thử với dữ liệu mẫu")
    parser.add_argument("--data-dir", type=str, default=None, help="Thư mục chứa dataset thật")
    parser.add_argument("--format", type=str, choices=["voc", "yolo"], default="yolo")
    parser.add_argument("--classes", type=str, default="", help="Danh sách tên lớp cách nhau bởi dấu phẩy")
    parser.add_argument("--n-classes", type=int, default=20)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--save-dir", type=str, default="checkpoints")
    args = parser.parse_args()

    if args.demo or not args.data_dir:
        run_demo(n_classes=args.n_classes)
    else:
        train_real(args)
