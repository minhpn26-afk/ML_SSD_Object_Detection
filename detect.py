import argparse
from datetime import datetime
from pathlib import Path
from typing import List, Optional
import torch
from PIL import Image, ImageDraw

from src import build_ssd300
from src.utils import preprocess_image

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def draw_detections(
    image_path: Path,
    boxes: torch.Tensor,
    labels: torch.Tensor,
    scores: torch.Tensor,
    class_names: List[str],
    output_path: Path,
) -> None:
    img = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(img)
    w, h = img.size

    for box, lbl, scr in zip(boxes.tolist(), labels.tolist(), scores.tolist()):
        xmin, ymin, xmax, ymax = box[0] * w, box[1] * h, box[2] * w, box[3] * h
        cls_name = class_names[lbl - 1] if 0 < lbl <= len(class_names) else f"class_{lbl}"
        text = f"{cls_name}: {scr:.2f}"
        draw.rectangle([xmin, ymin, xmax, ymax], outline="red", width=3)
        draw.text((xmin + 4, max(0, ymin - 14)), text, fill="red")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(output_path)
    print(f"[SAVED] Đã lưu ảnh kết quả tại {output_path}")


def resolve_default_detect_dir(weights_path: Optional[str]) -> Path:
    if weights_path:
        w_path = Path(weights_path).resolve()
        if w_path.parent.name == "checkpoints" and w_path.parent.parent.parent.name == "runs":
            return w_path.parent.parent / "detections"
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return Path("runs") / f"detect_{stamp}"


def run_detection_batch(
    model: torch.nn.Module,
    source_path: Path,
    output_dir: Path,
    class_names: List[str],
    device: torch.device,
    conf_threshold: float = 0.35,
    limit: int = 0,
) -> int:
    model.eval()
    if source_path.is_dir():
        image_files = sorted([p for p in source_path.iterdir() if p.suffix.lower() in IMAGE_EXTS])
        if limit > 0:
            image_files = image_files[:limit]
    else:
        image_files = [source_path]

    saved = 0
    for img_p in image_files:
        inp = preprocess_image(str(img_p)).to(device)
        preds = model.detect(inp, conf_threshold=conf_threshold)[0]
        out_file = output_dir / f"{img_p.stem}_det.jpg"
        draw_detections(img_p, preds["boxes"], preds["labels"], preds["scores"], class_names, out_file)
        saved += 1
    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description="Inference SK-SSD300")
    parser.add_argument("--image", type=str, required=True, help="Đường dẫn ảnh hoặc thư mục ảnh đầu vào")
    parser.add_argument("--weights", type=str, default=None, help="File .pth đã huấn luyện")
    parser.add_argument("--backbone", type=str, choices=["sk_resnet50", "sk_vgg16"], default="sk_resnet50")
    parser.add_argument("--classes", type=str, default="", help="Danh sách tên lớp cách nhau bởi dấu phẩy")
    parser.add_argument("--n-classes", type=int, default=20)
    parser.add_argument("--conf", type=float, default=0.35)
    parser.add_argument("--limit", type=int, default=0, help="Giới hạn số ảnh khi truyền thư mục (0 = tất cả)")
    parser.add_argument("--output", type=str, default=None, help="File hoặc thư mục lưu ảnh kết quả")
    args = parser.parse_args()

    class_names = [c.strip() for c in args.classes.split(",") if c.strip()]
    n_classes = len(class_names) if class_names else args.n_classes

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_ssd300(n_classes=n_classes, backbone=args.backbone, pretrained=False).to(device)
    if args.weights:
        ckpt = torch.load(args.weights, map_location=device)
        model.load_state_dict(ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt)

    src = Path(args.image)
    if args.output and src.is_file() and Path(args.output).suffix.lower() in IMAGE_EXTS:
        inp = preprocess_image(str(src)).to(device)
        preds = model.detect(inp, conf_threshold=args.conf)[0]
        print(preds)
        draw_detections(src, preds["boxes"], preds["labels"], preds["scores"], class_names, Path(args.output))
    else:
        out_dir = Path(args.output) if args.output else resolve_default_detect_dir(args.weights)
        run_detection_batch(model, src, out_dir, class_names, device, conf_threshold=args.conf, limit=args.limit)


if __name__ == "__main__":
    main()
