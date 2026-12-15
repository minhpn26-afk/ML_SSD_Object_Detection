import argparse
from typing import List
import torch
from PIL import Image, ImageDraw

from src import build_ssd300
from src.utils import preprocess_image


def draw_detections(
    image_path: str,
    boxes: torch.Tensor,
    labels: torch.Tensor,
    scores: torch.Tensor,
    class_names: List[str],
    output_path: str,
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

    img.save(output_path)
    print(f"[SAVED] Đã lưu ảnh kết quả tại {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Inference SK-SSD300")
    parser.add_argument("--image", type=str, required=True, help="Đường dẫn ảnh đầu vào")
    parser.add_argument("--weights", type=str, default=None, help="File .pth đã huấn luyện")
    parser.add_argument("--backbone", type=str, choices=["sk_resnet50", "sk_vgg16"], default="sk_resnet50")
    parser.add_argument("--classes", type=str, default="", help="Danh sách tên lớp cách nhau bởi dấu phẩy")
    parser.add_argument("--n-classes", type=int, default=20)
    parser.add_argument("--conf", type=float, default=0.35)
    parser.add_argument("--output", type=str, default=None, help="Đường dẫn lưu ảnh có vẽ bounding box")
    args = parser.parse_args()

    class_names = [c.strip() for c in args.classes.split(",") if c.strip()]
    n_classes = len(class_names) if class_names else args.n_classes

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_ssd300(n_classes=n_classes, backbone=args.backbone, pretrained=False).to(device)
    if args.weights:
        model.load_state_dict(torch.load(args.weights, map_location=device))

    inp = preprocess_image(args.image).to(device)
    preds = model.detect(inp, conf_threshold=args.conf)[0]
    print(preds)

    if args.output:
        draw_detections(args.image, preds["boxes"], preds["labels"], preds["scores"], class_names, args.output)


if __name__ == "__main__":
    main()
