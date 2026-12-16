import argparse
import csv
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import torch
from torch.utils.data import DataLoader

from src import VOCDetectionDataset, YOLODetectionDataset, build_ssd300, ssd_collate_fn
from src.utils import compute_iou


def compute_ap(recalls: torch.Tensor, precisions: torch.Tensor) -> float:
    mrec = torch.cat([torch.tensor([0.0]), recalls, torch.tensor([1.0])])
    mpre = torch.cat([torch.tensor([0.0]), precisions, torch.tensor([0.0])])
    for i in range(mpre.numel() - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = torch.where(mrec[1:] != mrec[:-1])[0]
    return float(torch.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]).item())


@torch.no_grad()
def evaluate_map(
    model: torch.nn.Module,
    dataloader: DataLoader,
    n_classes: int,
    device: torch.device,
    iou_threshold: float = 0.5,
    conf_threshold: float = 0.05,
) -> Tuple[float, Dict[int, float]]:
    model.eval()
    all_preds: Dict[int, List[Tuple[int, float, torch.Tensor]]] = {c: [] for c in range(1, n_classes + 1)}
    all_gts: Dict[int, Dict[int, Tuple[torch.Tensor, torch.Tensor]]] = {c: {} for c in range(1, n_classes + 1)}
    total_gts: Dict[int, int] = {c: 0 for c in range(1, n_classes + 1)}

    img_id = 0
    for images, gt_boxes_list, gt_labels_list in dataloader:
        images = images.to(device)
        detections = model.detect(images, conf_threshold=conf_threshold, iou_threshold=0.45)

        for b in range(images.size(0)):
            gt_boxes = gt_boxes_list[b].cpu()
            gt_labels = gt_labels_list[b].cpu()
            for c in range(1, n_classes + 1):
                mask_gt = gt_labels == c
                boxes_c = gt_boxes[mask_gt]
                all_gts[c][img_id] = (boxes_c, torch.zeros(boxes_c.size(0), dtype=torch.bool))
                total_gts[c] += int(boxes_c.size(0))

            det = detections[b]
            for box, lbl, scr in zip(det["boxes"].cpu(), det["labels"].cpu(), det["scores"].cpu()):
                c = int(lbl.item())
                if 1 <= c <= n_classes:
                    all_preds[c].append((img_id, float(scr.item()), box))

            img_id += 1

    aps: Dict[int, float] = {}
    for c in range(1, n_classes + 1):
        n_gt = total_gts[c]
        preds_c = sorted(all_preds[c], key=lambda x: x[1], reverse=True)
        if n_gt == 0 or not preds_c:
            aps[c] = 0.0
            continue

        tp = torch.zeros(len(preds_c))
        fp = torch.zeros(len(preds_c))

        for i, (im_id, _, pred_box) in enumerate(preds_c):
            gt_boxes_c, used = all_gts[c][im_id]
            if gt_boxes_c.numel() == 0:
                fp[i] = 1.0
                continue
            ious = compute_iou(pred_box.unsqueeze(0), gt_boxes_c).squeeze(0)
            best_iou, best_idx = ious.max(dim=0)
            if best_iou >= iou_threshold and not used[best_idx]:
                tp[i] = 1.0
                used[best_idx] = True
            else:
                fp[i] = 1.0

        tp_cum = torch.cumsum(tp, dim=0)
        fp_cum = torch.cumsum(fp, dim=0)
        recalls = tp_cum / max(n_gt, 1)
        precisions = tp_cum / torch.clamp(tp_cum + fp_cum, min=1e-6)
        aps[c] = compute_ap(recalls, precisions)

    valid_aps = [v for c, v in aps.items() if total_gts[c] > 0]
    mean_ap = sum(valid_aps) / max(len(valid_aps), 1)
    return mean_ap, aps


def save_eval_artifacts(
    mean_ap: float,
    aps: Dict[int, float],
    class_names: List[str],
    out_dir: Path,
    iou_threshold: float = 0.5,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "eval_results.csv"

    rows: List[Tuple[str, float]] = []
    for c, ap in aps.items():
        name = class_names[c - 1] if 0 < c <= len(class_names) else f"class_{c}"
        rows.append((name, ap * 100.0))

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["class_name", f"ap_at_{iou_threshold:.2f}_pct"])
        for name, val in rows:
            writer.writerow([name, f"{val:.2f}"])
        writer.writerow([f"mAP@{iou_threshold:.2f}", f"{mean_ap * 100:.2f}"])

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return

    names = [r[0] for r in rows]
    vals = [r[1] for r in rows]
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    bars = ax.bar(names, vals, color="#2563eb", alpha=0.88, width=0.55)
    ax.axhline(mean_ap * 100.0, color="#16a34a", linestyle="--", linewidth=1.8, label=f"mAP@{iou_threshold:.2f} = {mean_ap * 100:.2f}%")
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2.0, val + 1.0, f"{val:.1f}%", ha="center", va="bottom", fontsize=9)
    ax.set_ylim(0, min(100.0, max(vals + [mean_ap * 100.0, 20.0]) + 12.0))
    ax.set_ylabel("AP (%)")
    ax.set_title(f"Per-Class AP@{iou_threshold:.2f} & Overall mAP")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "per_class_ap.png", dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate mAP@0.5 for SK-SSD300")
    parser.add_argument("--data-dir", type=str, required=True, help="Thư mục tập val/test")
    parser.add_argument("--weights", type=str, required=True, help="Đường dẫn file .pth")
    parser.add_argument("--format", type=str, choices=["voc", "yolo"], default="yolo")
    parser.add_argument("--backbone", type=str, choices=["sk_resnet50", "sk_vgg16"], default="sk_resnet50")
    parser.add_argument("--classes", type=str, default="", help="Danh sách tên lớp cách nhau bởi dấu phẩy")
    parser.add_argument("--n-classes", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--out-dir", type=str, default=None, help="Thư mục lưu eval_results.csv và per_class_ap.png")
    args = parser.parse_args()

    class_names = [c.strip() for c in args.classes.split(",") if c.strip()]
    if args.format == "voc":
        dataset = VOCDetectionDataset(args.data_dir, class_names=class_names, train=False)
        n_classes = len(class_names)
    else:
        dataset = YOLODetectionDataset(args.data_dir, train=False)
        n_classes = len(class_names) if class_names else args.n_classes

    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0, collate_fn=ssd_collate_fn)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = build_ssd300(n_classes=n_classes, backbone=args.backbone, pretrained=False).to(device)
    ckpt = torch.load(args.weights, map_location=device)
    model.load_state_dict(ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt)

    mean_ap, aps = evaluate_map(model, loader, n_classes=n_classes, device=device, iou_threshold=args.iou)
    print(f"[EVAL] mAP@{args.iou:.2f} = {mean_ap * 100:.2f}%")
    for c, ap in aps.items():
        name = class_names[c - 1] if 0 < c <= len(class_names) else f"class_{c}"
        print(f"  - {name}: AP = {ap * 100:.2f}%")

    out_dir: Optional[Path] = Path(args.out_dir) if args.out_dir else None
    if out_dir is None:
        w_path = Path(args.weights).resolve()
        if w_path.parent.name == "checkpoints" and w_path.parent.parent.parent.name == "runs":
            out_dir = w_path.parent.parent / "reports"
    if out_dir is not None:
        save_eval_artifacts(mean_ap, aps, class_names, out_dir, iou_threshold=args.iou)
        print(f"[SAVED] Đã lưu bảng eval và biểu đồ cột tại {out_dir}")


if __name__ == "__main__":
    main()
