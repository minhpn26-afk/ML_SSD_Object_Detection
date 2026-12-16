import argparse
import csv
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src import SSDLoss, VOCDetectionDataset, YOLODetectionDataset, __version__, build_ssd300, ssd_collate_fn
from eval import evaluate_map, save_eval_artifacts
from detect import run_detection_batch


def create_experiment_dir(base_dir: Path = Path("runs")) -> Path:
    base_dir.mkdir(parents=True, exist_ok=True)
    existing = [p.name for p in base_dir.iterdir() if p.is_dir() and p.name.startswith("exp")]
    max_idx = 0
    for name in existing:
        prefix = name.split("_", 1)[0].replace("exp", "")
        if prefix.isdigit():
            max_idx = max(max_idx, int(prefix))
    stamp = datetime.now().strftime("%Y%m%d_%H%M")
    exp_dir = base_dir / f"exp{max_idx + 1:03d}_v{__version__}_{stamp}"
    exp_dir.mkdir(parents=True, exist_ok=True)
    return exp_dir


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


def write_run_summary(
    summary_path: Path,
    args: argparse.Namespace,
    device: torch.device,
    train_count: int,
    val_count: int,
    class_names: List[str],
    best_epoch: int,
    best_map: Optional[float],
    aps: Optional[Dict[int, float]],
    elapsed_sec: float,
) -> None:
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    lines = [
        f"ML_SSD_Object_Detection - Run Summary (v{__version__})",
        f"Timestamp      : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"Device         : {device} ({gpu_name})",
        f"Backbone       : {args.backbone} | Pretrained: {not args.no_pretrained} | AMP: {device.type == 'cuda' and not args.no_amp}",
        f"Dataset        : format={args.format} | train={train_count} | val={val_count}",
        f"Classes ({len(class_names)}) : {', '.join(class_names) if class_names else args.n_classes}",
        f"Hyperparams    : epochs={args.epochs} | batch_size={args.batch_size} | lr={args.lr} | freeze_bn={args.freeze_bn}",
        f"Resume From    : {args.resume or 'None'}",
        f"Elapsed Time   : {elapsed_sec / 60:.2f} min ({elapsed_sec:.1f} s)",
    ]
    if best_map is not None:
        lines.append(f"Best Val mAP@0.5: {best_map * 100:.2f}% (Epoch {best_epoch})")
    if aps:
        lines.append("Per-Class AP@0.5 (best.pth):")
        for c, ap in aps.items():
            name = class_names[c - 1] if 0 < c <= len(class_names) else f"class_{c}"
            lines.append(f"  - {name}: {ap * 100:.2f}%")
    summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def train_one_epoch(
    model: nn.Module,
    criterion: SSDLoss,
    optimizer: torch.optim.Optimizer,
    dataloader: Iterable[Tuple[torch.Tensor, List[torch.Tensor], List[torch.Tensor]]],
    device: torch.device,
    scaler: Optional[torch.amp.GradScaler] = None,
    freeze_bn: bool = False,
) -> float:
    model.train()
    if freeze_bn:
        for mod in model.modules():
            if isinstance(mod, nn.BatchNorm2d):
                mod.eval()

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
    print(f"[TRAIN] (v{__version__} | {backbone}) 1 step loss = {loss_val:.4f}")


def train_real(args: argparse.Namespace) -> None:
    start_ts = time.time()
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
    best_epoch = 0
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

    if args.save_dir or args.report_dir:
        save_dir = Path(args.save_dir or "checkpoints")
        report_dir = Path(args.report_dir or "reports")
        detect_dir = report_dir.parent / "detections"
    else:
        exp_dir = create_experiment_dir(Path(args.runs_dir))
        save_dir = exp_dir / "checkpoints"
        report_dir = exp_dir / "reports"
        detect_dir = exp_dir / "detections"

    save_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"[INFO] v{__version__} | Device: {device} | Backbone: {args.backbone} | AMP: {scaler is not None} "
        f"| Samples: {len(train_ds)} | Classes: {n_classes} | Output: {save_dir.parent}"
    )

    for epoch in range(start_epoch, args.epochs + 1):
        loss_val = train_one_epoch(
            model, criterion, optimizer, loader, device, scaler=scaler, freeze_bn=args.freeze_bn
        )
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
                best_epoch = epoch
                torch.save(model.state_dict(), save_dir / "best.pth")
        elif val_loader is None and loss_val < best_score:
            best_score = loss_val
            best_epoch = epoch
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

    final_aps: Optional[Dict[int, float]] = None
    final_map: Optional[float] = None
    best_weights = save_dir / "best.pth"
    if val_loader is not None and best_weights.exists():
        model.load_state_dict(torch.load(best_weights, map_location=device))
        final_map, final_aps = evaluate_map(model, val_loader, n_classes=n_classes, device=device)
        save_eval_artifacts(final_map, final_aps, class_names, report_dir, iou_threshold=0.5)
        print(f"[FINAL EVAL] best.pth mAP@0.5 = {final_map * 100:.2f}% -> đã lưu tại {report_dir / 'eval_results.csv'}")

        if args.detect_samples > 0 and args.val_dir:
            val_img_dir = Path(args.val_dir) / ("JPEGImages" if args.format == "voc" else "images")
            if val_img_dir.exists():
                run_detection_batch(
                    model, val_img_dir, detect_dir, class_names, device, conf_threshold=0.30, limit=args.detect_samples
                )

    elapsed = time.time() - start_ts
    write_run_summary(
        report_dir / "run_summary.txt",
        args=args,
        device=device,
        train_count=len(train_ds),
        val_count=len(val_ds) if val_ds is not None else 0,
        class_names=class_names,
        best_epoch=best_epoch,
        best_map=final_map if final_map is not None else (best_score if val_loader is not None else None),
        aps=final_aps,
        elapsed_sec=elapsed,
    )
    print(f"[DONE] Hoàn tất! Toàn bộ weights, báo cáo và ảnh demo nằm trong: {save_dir.parent}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train SK-SSD300")
    parser.add_argument("--demo", action="store_true", help="Chạy kiểm thử với dữ liệu mẫu")
    parser.add_argument("--data-dir", type=str, default=None, help="Thư mục dữ liệu train")
    parser.add_argument("--val-dir", type=str, default=None, help="Thư mục dữ liệu val (để đo mAP và chọn best.pth)")
    parser.add_argument("--format", type=str, choices=["voc", "yolo"], default="yolo")
    parser.add_argument("--backbone", type=str, choices=["sk_resnet50", "sk_vgg16"], default="sk_resnet50")
    parser.add_argument("--no-pretrained", action="store_true", help="Tắt trọng số pretrained ImageNet")
    parser.add_argument("--no-amp", action="store_true", help="Tắt Mixed Precision (FP16)")
    parser.add_argument("--freeze-bn", action="store_true", help="Giữ cố định BatchNorm khi fine-tune (--resume)")
    parser.add_argument("--resume", type=str, default=None, help="Đường dẫn .pth để nạp lại và train tiếp")
    parser.add_argument("--reset-lr", action="store_true", help="Đặt lại epoch/lr mới khi nạp resume_state.pth")
    parser.add_argument("--classes", type=str, default="", help="Danh sách tên lớp cách nhau bởi dấu phẩy")
    parser.add_argument("--n-classes", type=int, default=20)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--eval-every", type=int, default=5)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--runs-dir", type=str, default="runs", help="Thư mục gốc tự động tạo expNNN_vX.Y.Z_...")
    parser.add_argument("--save-dir", type=str, default=None, help="Tùy chọn ghi đè thư mục checkpoints")
    parser.add_argument("--report-dir", type=str, default=None, help="Tùy chọn ghi đè thư mục reports")
    parser.add_argument("--detect-samples", type=int, default=6, help="Số ảnh val tự chạy detect cuối train (0 để tắt)")
    args = parser.parse_args()

    if args.demo or not args.data_dir:
        run_demo(n_classes=args.n_classes, backbone=args.backbone)
    else:
        train_real(args)
