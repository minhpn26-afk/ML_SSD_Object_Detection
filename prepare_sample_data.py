import shutil
import urllib.request
import zipfile
from pathlib import Path

COCO128_URL = "https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip"


def main() -> None:
    data_dir = Path("data")
    data_dir.mkdir(parents=True, exist_ok=True)
    zip_path = data_dir / "coco128.zip"

    if not zip_path.exists():
        print(f"[INFO] Đang tải COCO128 (~7MB) từ {COCO128_URL} ...")
        urllib.request.urlretrieve(COCO128_URL, zip_path)

    extract_dir = data_dir / "_raw"
    if extract_dir.exists():
        shutil.rmtree(extract_dir)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(extract_dir)

    src_imgs = extract_dir / "coco128" / "images" / "train2017"
    src_lbls = extract_dir / "coco128" / "labels" / "train2017"
    images = sorted(src_imgs.glob("*.jpg"))

    split_idx = int(len(images) * 0.8)  # ~102 ảnh train, ~26 ảnh val
    splits = {"train": images[:split_idx], "val": images[split_idx:]}

    for split_name, img_list in splits.items():
        out_img_dir = data_dir / split_name / "images"
        out_lbl_dir = data_dir / split_name / "labels"
        out_img_dir.mkdir(parents=True, exist_ok=True)
        out_lbl_dir.mkdir(parents=True, exist_ok=True)

        for img_p in img_list:
            shutil.copy2(img_p, out_img_dir / img_p.name)
            lbl_p = src_lbls / f"{img_p.stem}.txt"
            if lbl_p.exists():
                shutil.copy2(lbl_p, out_lbl_dir / lbl_p.name)

    shutil.rmtree(extract_dir)
    print(f"[DONE] Đã chuẩn bị xong: {len(splits['train'])} ảnh train, {len(splits['val'])} ảnh val tại ./data/")
    print("Chạy huấn luyện ngay với lệnh:")
    print("  python3 train.py --data-dir ./data/train --format yolo --n-classes 80 --epochs 30 --batch-size 8")


if __name__ == "__main__":
    main()
