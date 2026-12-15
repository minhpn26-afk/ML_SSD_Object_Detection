import argparse
import csv
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple
import torch
from torch.utils.data import DataLoader

from src import SSDLoss, VOCDetectionDataset, YOLODetectionDataset, build_ssd300, ssd_collate_fn
from eval import evaluate_map


def save_training_curves(history: List[Dict[str, Optional[float]]], out_path: Path) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return

    epochs = [int(h["epoch"]) for h in history]
    losses = [float(h["train_loss"]) for h in history]
    val_epochs = [int(h["epoch"]) for h in history if h["val_map_05"] is not None]
    val_maps = [float(h["val_map_05"]) * 100.0 for h in history if h["val_map_05"] is not None]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].plot(epochs, losses, marker="o", markersize=3, linewidth=1.8, color="#2563eb")
    axes[0].set_title("Training Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(True, linestyle="--", alpha=0.4)

    if val_maps:
        axes[1].plot(val_epochs, val_maps, marker="s", markersize=4, linewidth=1.8, color="#16a34a")
    axes[1].set_title("Validation mAP@0.5 (%)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("mAP@0.5 (%)")
    axes[1].grid(True, linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def write_history_csv(history: List[Dict[str, Optional[float]]], csv_path: Path) -> None:
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "train_loss", "lr", "val_map_05"])
        for row in history:
            val_str = f"{row['val_map_05'] * 100:.2f}%" if row["val_map_05"] is not None else ""
            writer.writerow([int(row["epoch"]), f"{row['train_loss']:.4f}", f"{row['lr']:.6f}", val_str])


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

    model = build_ssd300(
        n_classes=n_classes,
        backbone=args.backbone,
        pretrained=(not args.no_pretrained) and (args.resume is None),
    ).to(device)
    criterion = SSDLoss(model.priors).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.epochs, 1))
    scaler = torch.amp.GradScaler("cuda") if (device.type == "cuda" and not args.no_amp) else None

    start_epoch = 1
    best_score = -1.0 if val_loader is not None else float("inf")
    history: List[Dict[str, Optional[float]]] = []

    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        if isinstance(ckpt, dict) and "model" in ckpt:
            model.load_state_dict(ckpt["model"])
            if not args.reset_lr:
                if "optimizer" in ckpt:
                    optimizer.load_state_dict(ckpt["optimizer"])
                if "scheduler" in ckpt:
                    scheduler.load_state_dict(ckpt["scheduler"])
                if scaler is not None and ckpt.get("scaler") is not None:
                    scaler.load_state_dict(ckpt["scaler"])
                start_epoch = int(ckpt.get("epoch", 0)) + 1
                best_score = float(ckpt.get("best_score", best_score))
                history = list(ckpt.get("history", []))
            print(f"[RESUME] Nạp checkpoint đầy đủ từ {args.resume} (bắt đầu epoch {start_epoch})")
        else:
            model.load_state_dict(ckpt)
            print(f"[RESUME] Nạp trọng số mô hình từ {args.resume} (fine-tune với lr={args.lr})")

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    report_dir = Path(args.report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"[INFO] Device: {device} | Backbone: {args.backbone} | Pretrained: {not args.no_pretrained} "
        f"| AMP: {scaler is not None} | Samples: {len(train_ds)} | Classes: {n_classes}"
    )

    for epoch in range(start_epoch, args.epochs + 1):
        loss_val = train_one_epoch(model, criterion, optimizer, loader, device, scaler=scaler)
        scheduler.step()
        current_lr = float(scheduler.get_last_lr()[0])
        msg = f"[EPOCH {epoch:03d}/{args.epochs:03d}] loss = {loss_val:.4f} | lr = {current_lr:.6f}"

        torch.save(model.state_dict(), save_dir / "last.pth")

        val_map_val: Optional[float] = None
        if val_loader is not None and (epoch % args.eval_every == 0 or epoch == args.epochs):
            mean_ap, _ = evaluate_map(model, val_loader, n_classes=n_classes, device=device)
            val_map_val = float(mean_ap)
            msg += f" | val mAP@0.5 = {mean_ap * 100:.2f}%"
            if mean_ap > best_score:
                best_score = mean_ap
                torch.save(model.state_dict(), save_dir / "best.pth")
        elif val_loader is None and loss_val < best_score:
            best_score = loss_val
            torch.save(model.state_dict(), save_dir / "best.pth")

        history.append({"epoch": float(epoch), "train_loss": float(loss_val), "lr": current_lr, "val_map_05": val_map_val})
        write_history_csv(history, report_dir / "history.csv")

        torch.save(
            {
                "epoch": epoch,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict() if scaler is not None else None,
                "best_score": best_score,
                "history": history,
            },
            save_dir / "resume_state.pth",
        )

        if val_map_val is not None or epoch == args.epochs:
            save_training_curves(history, report_dir / "training_curves.png")

        print(msg)

    print(f"[DONE] Đã lưu weights tốt nhất tại {save_dir / 'best.pth'} và báo cáo tại {report_dir}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train SK-SSD300")
    parser.add_argument("--demo", action="store_true", help="Chạy kiểm thử với dữ liệu mẫu")
    parser.add_argument("--data-dir", type=str, default=None, help="Thư mục dữ liệu train")
    parser.add_argument("--val-dir", type=str, default=None, help="Thư mục dữ liệu val (để đo mAP và chọn best.pth)")
    parser.add_argument("--format", type=str, choices=["voc", "yolo"], default="yolo")
    parser.add_argument("--backbone", type=str, choices=["sk_resnet50", "sk_vgg16"], default="sk_resnet50")
    parser.add_argument("--no-pretrained", action="store_true", help="Tắt trọng số pretrained ImageNet")
    parser.add_argument("--no-amp", action="store_true", help="Tắt Mixed Precision (FP16)")
    parser.add_argument("--resume", type=str, default=None, help="Đường dẫn .pth để nạp lại và train tiếp")
    parser.add_argument("--reset-lr", action="store_true", help="Đặt lại epoch/lr mới khi nạp resume_state.pth")
    parser.add_argument("--classes", type=str, default="", help="Danh sách tên lớp cách nhau bởi dấu phẩy")
    parser.add_argument("--n-classes", type=int, default=20)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--eval-every", type=int, default=5)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--save-dir", type=str, default="checkpoints")
    parser.add_argument("--report-dir", type=str, default="reports")
    args = parser.parse_args()

    if args.demo or not args.data_dir:
        run_demo(n_classes=args.n_classes, backbone=args.backbone)
    else:
        train_real(args)
