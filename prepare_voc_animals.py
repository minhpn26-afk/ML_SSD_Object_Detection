import argparse
import random
import shutil
import tarfile
import urllib.request
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path
from typing import List, Set

VOC2007_URLS = [
    "https://pjreddie.com/media/files/VOCtrainval_06-Nov-2007.tar",
    "http://host.robots.ox.ac.uk/pascal/VOC/voc2007/VOCtrainval_06-Nov-2007.tar",
]

DEFAULT_ANIMAL_CLASSES = ["bird", "cat", "cow", "dog", "horse", "sheep"]


def download_with_progress(urls: List[str], dest: Path) -> None:
    def _reporthook(block_num: int, block_size: int, total_size: int) -> None:
        if total_size > 0:
            pct = min(100.0, block_num * block_size * 100.0 / total_size)
            mb_done = block_num * block_size / (1024 * 1024)
            mb_total = total_size / (1024 * 1024)
            print(f"\r[DOWNLOAD] {pct:5.1f}% ({mb_done:.1f}/{mb_total:.1f} MB)", end="", flush=True)

    last_err = None
    for url in urls:
        try:
            print(f"[INFO] Đang tải Pascal VOC 2007 (~439 MB) từ: {url}")
            urllib.request.urlretrieve(url, dest, reporthook=_reporthook)
            print()
            return
        except Exception as exc:
            print(f"\n[WARN] Không tải được từ {url}: {exc}")
            last_err = exc
    raise RuntimeError(f"Tải Pascal VOC 2007 thất bại: {last_err}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Tải Pascal VOC 2007 và lọc bộ dữ liệu động vật")
    parser.add_argument(
        "--classes",
        type=str,
        default=",".join(DEFAULT_ANIMAL_CLASSES),
        help="Danh sách lớp động vật cần lọc (mặc định: bird,cat,cow,dog,horse,sheep)",
    )
    parser.add_argument("--val-ratio", type=float, default=0.2, help="Tỷ lệ tập validation (mặc định 0.2)")
    args = parser.parse_args()

    target_classes: Set[str] = {c.strip() for c in args.classes.split(",") if c.strip()}
    data_dir = Path("data")
    data_dir.mkdir(parents=True, exist_ok=True)
    tar_path = data_dir / "VOCtrainval_06-Nov-2007.tar"

    if not tar_path.exists():
        download_with_progress(VOC2007_URLS, tar_path)
    else:
        print(f"[INFO] Đã tìm thấy file có sẵn: {tar_path}")

    raw_dir = data_dir / "_voc_raw"
    voc_root = raw_dir / "VOCdevkit" / "VOC2007"
    if not voc_root.exists():
        print("[INFO] Đang giải nén VOCtrainval_06-Nov-2007.tar ...")
        with tarfile.open(tar_path, "r") as tf:
            tf.extractall(raw_dir)

    ann_dir = voc_root / "Annotations"
    img_dir = voc_root / "JPEGImages"

    valid_pairs = []
    class_counts: Counter = Counter()

    for xml_path in sorted(ann_dir.glob("*.xml")):
        root = ET.parse(xml_path).getroot()
        matched_in_img = []
        for obj in root.findall("object"):
            name = (obj.findtext("name") or "").strip()
            if name in target_classes:
                matched_in_img.append(name)

        if not matched_in_img:
            continue

        filename = root.findtext("filename") or f"{xml_path.stem}.jpg"
        img_path = img_dir / filename
        if img_path.exists():
            valid_pairs.append((img_path, xml_path))
            class_counts.update(matched_in_img)

    random.seed(42)
    random.shuffle(valid_pairs)
    split_idx = int(len(valid_pairs) * (1.0 - args.val_ratio))
    splits = {"train": valid_pairs[:split_idx], "val": valid_pairs[split_idx:]}

    for split_name, pairs in splits.items():
        out_split = data_dir / split_name
        if out_split.exists():
            shutil.rmtree(out_split)
        out_imgs = out_split / "JPEGImages"
        out_anns = out_split / "Annotations"
        out_imgs.mkdir(parents=True, exist_ok=True)
        out_anns.mkdir(parents=True, exist_ok=True)

        for img_p, xml_p in pairs:
            shutil.copy2(img_p, out_imgs / img_p.name)
            shutil.copy2(xml_p, out_anns / xml_p.name)

    shutil.rmtree(raw_dir)
    cls_str = ",".join(sorted(target_classes))
    print(f"[DONE] Đã chuẩn bị xong bộ động vật Pascal VOC 2007:")
    print(f"  - Train: {len(splits['train'])} ảnh | Val: {len(splits['val'])} ảnh")
    print(f"  - Số lượng khung nhãn theo lớp: {dict(class_counts)}")
    print("\nChạy huấn luyện trên GTX 1060 6GB với lệnh:")
    print(
        f"  python train.py --data-dir ./data/train --val-dir ./data/val "
        f"--format voc --classes {cls_str} --epochs 60 --batch-size 8"
    )


if __name__ == "__main__":
    main()
