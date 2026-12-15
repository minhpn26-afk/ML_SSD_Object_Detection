import argparse
from pathlib import Path
from typing import Iterable, List, Optional, Tuple
import torch
from torch.utils.data import DataLoader

from src import SSDLoss, VOCDetectionDataset, YOLODetectionDataset, build_ssd300, ssd_collate_fn
from eval import evaluate_map


def train_one_epoch(
    model: torch.nn.Module,
    criterion: SSDLoss,
    optimizer: torch.optim.Optimizer,
    dataloader: Iterable[Tuple[torch.Tensor, List[torch.Tensor], List[torch.Tensor]]],
    device: torch.device,
    scaler: Optional[torch.amp.GradScaler] = None,
) -> float:
    model.train()
    total_loss = 0.0
    steps = 0
    use_amp = scaler is not None and device.type == "cuda"

    for images, gt_boxes, gt_labels in dataloader:
        images = images.to(device, non_blocking=True)
        optimizer.zero_grad()

        with torch.amp.autocast("cuda", enabled=use_amp):
            pred_locs, pred_confs = model(images)
            loss = criterion(pred_locs, pred_confs, gt_boxes, gt_labels)

        if use_amp:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
            optimizer.step()

        total_loss += float(loss.item())
        steps += 1
    return total_loss / max(steps, 1)


def run_demo(n_classes: int = 20, backbone: str = "sk_resnet50") -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_ssd300(n_classes=n_classes, backbone=backbone, pretrained=False).to(device)
    criterion = SSDLoss(model.priors).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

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
    print(f"[TRAIN] ({backbone}) 1 step loss = {loss_val:.4f}")


def train_real(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    class_names = [c.strip() for c in args.classes.split(",") if c.strip()]

    if args.format == "voc":
        if not class_names:
            raise ValueError("Cần truyền --classes khi dùng chuẩn VOC.")
        train_ds = VOCDetectionDataset(args.data_dir, class_names=class_names, train=True)
        val_ds = VOCDetectionDataset(args.val_dir, class_names=class_names, train=False) if args.val_dir else None
        n_classes = len(class_names)
    else:
        train_ds = YOLODetectionDataset(args.data_dir, train=True)
        val_ds = YOLODetectionDataset(args.val_dir, train=False) if args.val_dir else None
        n_classes = len(class_names) if class_names else args.n_classes

    loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=(device.type == "cuda"),
        collate_fn=ssd_collate_fn,
    )
    val_loader = (
        DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers, collate_fn=ssd_collate_fn)
        if val_ds is not None
        else None
    )

    model = build_ssd300(n_classes=n_classes, backbone=args.backbone, pretrained=not args.no_pretrained).to(device)
    criterion = SSDLoss(model.priors).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.epochs, 1))
    scaler = torch.amp.GradScaler("cuda") if (device.type == "cuda" and not args.no_amp) else None

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    best_score = -1.0 if val_loader is not None else float("inf")

    print(
        f"[INFO] Device: {device} | Backbone: {args.backbone} | Pretrained: {not args.no_pretrained} "
        f"| AMP: {scaler is not None} | Samples: {len(train_ds)} | Classes: {n_classes}"
    )

    for epoch in range(1, args.epochs + 1):
        loss_val = train_one_epoch(model, criterion, optimizer, loader, device, scaler=scaler)
        scheduler.step()
        msg = f"[EPOCH {epoch:03d}/{args.epochs:03d}] loss = {loss_val:.4f} | lr = {scheduler.get_last_lr()[0]:.6f}"

        torch.save(model.state_dict(), save_dir / "last.pth")

        if val_loader is not None and (epoch % args.eval_every == 0 or epoch == args.epochs):
            mean_ap, _ = evaluate_map(model, val_loader, n_classes=n_classes, device=device)
            msg += f" | val mAP@0.5 = {mean_ap * 100:.2f}%"
            if mean_ap > best_score:
                best_score = mean_ap
                torch.save(model.state_dict(), save_dir / "best.pth")
        elif val_loader is None and loss_val < best_score:
            best_score = loss_val
            torch.save(model.state_dict(), save_dir / "best.pth")

        print(msg)

    print(f"[DONE] Đã lưu weights tốt nhất tại {save_dir / 'best.pth'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train SK-SSD300")
    parser.add_argument("--demo", action="store_true", help="Chạy kiểm thử với dữ liệu mẫu")
    parser.add_argument("--data-dir", type=str, default=None, help="Thư mục dữ liệu train")
    parser.add_argument("--val-dir", type=str, default=None, help="Thư mục dữ liệu val (để đo mAP và chọn best.pth)")
    parser.add_argument("--format", type=str, choices=["voc", "yolo"], default="yolo")
    parser.add_argument("--backbone", type=str, choices=["sk_resnet50", "sk_vgg16"], default="sk_resnet50")
    parser.add_argument("--no-pretrained", action="store_true", help="Tắt trọng số pretrained ImageNet")
    parser.add_argument("--no-amp", action="store_true", help="Tắt Mixed Precision (FP16)")
    parser.add_argument("--classes", type=str, default="", help="Danh sách tên lớp cách nhau bởi dấu phẩy")
    parser.add_argument("--n-classes", type=int, default=20)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--eval-every", type=int, default=5)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--save-dir", type=str, default="checkpoints")
    args = parser.parse_args()

    if args.demo or not args.data_dir:
        run_demo(n_classes=args.n_classes, backbone=args.backbone)
    else:
        train_real(args)
