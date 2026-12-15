import random
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import List, Tuple

import torch
from PIL import Image, ImageEnhance, ImageFile
from torch.utils.data import Dataset

ImageFile.LOAD_TRUNCATED_IMAGES = True


def _pil_to_tensor(img: Image.Image) -> torch.Tensor:
    raw = bytearray(img.tobytes())
    arr = torch.frombuffer(raw, dtype=torch.uint8).view(img.height, img.width, 3)
    tensor = arr.permute(2, 0, 1).float() / 255.0
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    return (tensor - mean) / std


def _random_zoom_out(
    img: Image.Image,
    boxes: torch.Tensor,
    max_scale: float = 1.8,
) -> Tuple[Image.Image, torch.Tensor]:
    w, h = img.size
    scale = random.uniform(1.1, max_scale)
    new_w, new_h = int(w * scale), int(h * scale)
    left = random.randint(0, new_w - w)
    top = random.randint(0, new_h - h)

    canvas = Image.new("RGB", (new_w, new_h), (123, 117, 104))
    canvas.paste(img, (left, top))

    abs_boxes = boxes.clone()
    abs_boxes[:, [0, 2]] = abs_boxes[:, [0, 2]] * w + left
    abs_boxes[:, [1, 3]] = abs_boxes[:, [1, 3]] * h + top
    abs_boxes[:, [0, 2]] /= new_w
    abs_boxes[:, [1, 3]] /= new_h
    return canvas, abs_boxes


def _augment_sample(
    img: Image.Image,
    boxes: torch.Tensor,
    size: Tuple[int, int] = (300, 300),
    train: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if train:
        if random.random() < 0.4 and boxes.numel() > 0:
            img, boxes = _random_zoom_out(img, boxes)

        if random.random() < 0.5 and boxes.numel() > 0:
            img = img.transpose(Image.FLIP_LEFT_RIGHT)
            old_xmin = boxes[:, 0].clone()
            old_xmax = boxes[:, 2].clone()
            boxes[:, 0] = 1.0 - old_xmax
            boxes[:, 2] = 1.0 - old_xmin

        if random.random() < 0.5:
            img = ImageEnhance.Brightness(img).enhance(random.uniform(0.8, 1.2))
        if random.random() < 0.5:
            img = ImageEnhance.Contrast(img).enhance(random.uniform(0.8, 1.2))
        if random.random() < 0.5:
            img = ImageEnhance.Color(img).enhance(random.uniform(0.8, 1.2))

    img = img.resize(size)
    return _pil_to_tensor(img), boxes.clamp(0.0, 1.0)


class VOCDetectionDataset(Dataset):
    """Dataset chuẩn Pascal VOC (thư mục chứa JPEGImages/ và Annotations/*.xml)."""

    def __init__(
        self,
        root_dir: str,
        class_names: List[str],
        image_size: Tuple[int, int] = (300, 300),
        train: bool = True,
    ) -> None:
        self.root = Path(root_dir)
        self.img_dir = self.root / "JPEGImages"
        self.ann_dir = self.root / "Annotations"
        self.class_to_idx = {name: i + 1 for i, name in enumerate(class_names)}
        self.image_size = image_size
        self.train = train
        self.xml_files = sorted(self.ann_dir.glob("*.xml"))

    def __len__(self) -> int:
        return len(self.xml_files)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        xml_path = self.xml_files[idx]
        tree = ET.parse(xml_path)
        root = tree.getroot()

        filename = root.findtext("filename") or f"{xml_path.stem}.jpg"
        img_path = self.img_dir / filename
        if not img_path.exists():
            for ext in (".jpg", ".jpeg", ".png"):
                candidate = self.img_dir / f"{xml_path.stem}{ext}"
                if candidate.exists():
                    img_path = candidate
                    break

        img = Image.open(img_path).convert("RGB")
        w, h = img.size

        boxes, labels = [], []
        for obj in root.findall("object"):
            name = (obj.findtext("name") or "").strip()
            if name not in self.class_to_idx:
                continue
            bnd = obj.find("bndbox")
            if bnd is None:
                continue
            xmin = float(bnd.findtext("xmin", "0")) / w
            ymin = float(bnd.findtext("ymin", "0")) / h
            xmax = float(bnd.findtext("xmax", "0")) / w
            ymax = float(bnd.findtext("ymax", "0")) / h
            if xmax > xmin and ymax > ymin:
                boxes.append([xmin, ymin, xmax, ymax])
                labels.append(self.class_to_idx[name])

        boxes_t = torch.tensor(boxes, dtype=torch.float32) if boxes else torch.zeros((0, 4), dtype=torch.float32)
        labels_t = torch.tensor(labels, dtype=torch.long) if labels else torch.zeros((0,), dtype=torch.long)
        img_t, boxes_t = _augment_sample(img, boxes_t, size=self.image_size, train=self.train)
        return img_t, boxes_t, labels_t


class YOLODetectionDataset(Dataset):
    """Dataset chuẩn YOLO (thư mục chứa images/ và labels/*.txt với class_id cx cy w h)."""

    def __init__(
        self,
        root_dir: str,
        image_size: Tuple[int, int] = (300, 300),
        train: bool = True,
    ) -> None:
        self.root = Path(root_dir)
        self.img_dir = self.root / "images"
        self.lbl_dir = self.root / "labels"
        self.image_size = image_size
        self.train = train
        self.img_files = sorted(
            [p for p in self.img_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
        )

    def __len__(self) -> int:
        return len(self.img_files)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        img_path = self.img_files[idx]
        lbl_path = self.lbl_dir / f"{img_path.stem}.txt"
        img = Image.open(img_path).convert("RGB")

        boxes, labels = [], []
        if lbl_path.exists():
            for line in lbl_path.read_text(encoding="utf-8").splitlines():
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                cls_id = int(float(parts[0])) + 1
                cx, cy, bw, bh = map(float, parts[1:5])
                xmin, ymin = cx - 0.5 * bw, cy - 0.5 * bh
                xmax, ymax = cx + 0.5 * bw, cy + 0.5 * bh
                if xmax > xmin and ymax > ymin:
                    boxes.append([xmin, ymin, xmax, ymax])
                    labels.append(cls_id)

        boxes_t = torch.tensor(boxes, dtype=torch.float32) if boxes else torch.zeros((0, 4), dtype=torch.float32)
        labels_t = torch.tensor(labels, dtype=torch.long) if labels else torch.zeros((0,), dtype=torch.long)
        img_t, boxes_t = _augment_sample(img, boxes_t, size=self.image_size, train=self.train)
        return img_t, boxes_t, labels_t


def ssd_collate_fn(batch: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]):
    images = torch.stack([b[0] for b in batch], dim=0)
    boxes = [b[1] for b in batch]
    labels = [b[2] for b in batch]
    return images, boxes, labels
