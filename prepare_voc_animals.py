import argparse
import random
import shutil
import tarfile
import urllib.request
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path
from typing import Dict, List, Set, Tuple

VOC2007_URLS = [
    "https://pjreddie.com/media/files/VOCtrainval_06-Nov-2007.tar",
    "http://host.robots.ox.ac.uk/pascal/VOC/voc2007/VOCtrainval_06-Nov-2007.tar",
]

VOC2012_URLS = [
    "https://dataset.bj.bcebos.com/voc/VOCtrainval_11-May-2012.tar",
    "http://host.robots.ox.ac.uk/pascal/VOC/voc2012/VOCtrainval_11-May-2012.tar",
]

DEFAULT_ANIMAL_CLASSES = ["bird", "cat", "cow", "dog", "horse", "sheep"]


def download_with_progress(urls: List[str], dest: Path, label: str) -> None:
    def _reporthook(block_num: int, block_size: int, total_size: int) -> None:
        if total_size > 0:
            pct = min(100.0, block_num * block_size * 100.0 / total_size)
            mb_done = block_num * block_size / (1024 * 1024)
            mb_total = total_size / (1024 * 1024)
            print(f"\r[DOWNLOAD] {pct:5.1f}% ({mb_done:.1f}/{mb_total:.1f} MB)", end="", flush=True)

    last_err = None
    for url in urls:
        try:
            print(f"[INFO] Đang tải {label} từ: {url}")
            urllib.request.urlretrieve(url, dest, reporthook=_reporthook)
            print()
            return
        except Exception as exc:
            print(f"\n[WARN] Không tải được từ {url}: {exc}")
            last_err = exc
            if dest.exists():
                dest.unlink()
    raise RuntimeError(f"Tải {label} thất bại: {last_err}")


def collect_voc_year(
    data_dir: Path,
    tar_name: str,
    urls: List[str],
    voc_subpath: str,
    label: str,
    target_classes: Set[str],
    seen_stems: Set[str],
) -> Tuple[List[Tuple[Path, Path]], Counter]:
    tar_path = data_dir / tar_name
    if not tar_path.exists():
        download_with_progress(urls, tar_path, label)
    else:
        print(f"[INFO] Đã tìm thấy file có sẵn: {tar_path}")

    raw_dir = data_dir / f"_raw_{voc_subpath}"
    voc_root = raw_dir / "VOCdevkit" / voc_subpath
    if not voc_root.exists():
        print(f"[INFO] Đang giải nén {tar_name} ...")
        with tarfile.open(tar_path, "r") as tf:
            tf.extractall(raw_dir)

    ann_dir = voc_root / "Annotations"
    img_dir = voc_root / "JPEGImages"
    pairs: List[Tuple[Path, Path]] = []
    counts: Counter = Counter()

    for xml_path in sorted(ann_dir.glob("*.xml")):
        if xml_path.stem in seen_stems:
            continue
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
            seen_stems.add(xml_path.stem)
            pairs.append((img_path, xml_path))
            counts.update(matched_in_img)

    return pairs, counts


def main() -> None:
    parser = argparse.ArgumentParser(description="Tải Pascal VOC 2007 (+ tùy chọn VOC 2012) và lọc bộ động vật")
    parser.add_argument(
        "--classes",
        type=str,
        default=",".join(DEFAULT_ANIMAL_CLASSES),
        help="Danh sách lớp động vật cần lọc (mặc định: bird,cat,cow,dog,horse,sheep)",
    )
    parser.add_argument("--val-ratio", type=float, default=0.2, help="Tỷ lệ tập validation (mặc định 0.2)")
    parser.add_argument(
        "--include-voc2012",
        action="store_true",
        help="Tải và gộp thêm Pascal VOC 2012 (~1.9 GB) để tăng gấp ~2.5-3 lần số ảnh",
    )
    args = parser.parse_args()

    target_classes: Set[str] = {c.strip() for c in args.classes.split(",") if c.strip()}
    data_dir = Path("data")
    data_dir.mkdir(parents=True, exist_ok=True)

    seen_stems: Set[str] = set()
    valid_pairs, class_counts = collect_voc_year(
        data_dir,
        "VOCtrainval_06-Nov-2007.tar",
        VOC2007_URLS,
        "VOC2007",
        "Pascal VOC 2007 (~439 MB)",
        target_classes,
        seen_stems,
    )

    if args.include_voc2012:
        pairs_12, counts_12 = collect_voc_year(
            data_dir,
            "VOCtrainval_11-May-2012.tar",
            VOC2012_URLS,
            "VOC2012",
            "Pascal VOC 2012 (~1.9 GB)",
            target_classes,
            seen_stems,
        )
        valid_pairs.extend(pairs_12)
        class_counts.update(counts_12)

    random.seed(42)
    random.shuffle(valid_pairs)
    split_idx = int(len(valid_pairs) * (1.0 - args.val_ratio))
    splits: Dict[str, List[Tuple[Path, Path]]] = {"train": valid_pairs[:split_idx], "val": valid_pairs[split_idx:]}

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

    for raw_folder in data_dir.glob("_raw_VOC*"):
        shutil.rmtree(raw_folder, ignore_errors=True)

    cls_str = ",".join(sorted(target_classes))
    src_note = "VOC 2007 + 2012" if args.include_voc2012 else "VOC 2007"
    print(f"[DONE] Đã chuẩn bị xong bộ động vật ({src_note}):")
    print(f"  - Train: {len(splits['train'])} ảnh | Val: {len(splits['val'])} ảnh")
    print(f"  - Số lượng khung nhãn theo lớp: {dict(class_counts)}")
    print("\nChạy huấn luyện trên GTX 1060 6GB với lệnh:")
    print(
        f"  python train.py --data-dir ./data/train --val-dir ./data/val "
        f"--format voc --classes {cls_str} --epochs 60 --batch-size 16"
    )


if __name__ == "__main__":
    main()
