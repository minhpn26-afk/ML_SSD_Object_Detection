import argparse
import shutil
import urllib.request
import zipfile
from pathlib import Path
from typing import Dict, List, Optional

COCO128_URL = "https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip"


def filter_and_copy(
    img_p: Path,
    lbl_p: Path,
    out_img_dir: Path,
    out_lbl_dir: Path,
    id_map: Optional[Dict[int, int]],
) -> bool:
    if not lbl_p.exists():
        return False

    kept_lines: List[str] = []
    for line in lbl_p.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        orig_id = int(float(parts[0]))
        if id_map is None:
            kept_lines.append(line.strip())
        elif orig_id in id_map:
            new_id = id_map[orig_id]
            kept_lines.append(f"{new_id} " + " ".join(parts[1:5]))

    if not kept_lines:
        return False

    shutil.copy2(img_p, out_img_dir / img_p.name)
    (out_lbl_dir / lbl_p.name).write_text("\n".join(kept_lines) + "\n", encoding="utf-8")
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Tải COCO128 và tùy chọn lọc ít lớp")
    parser.add_argument(
        "--keep-ids",
        type=str,
        default="",
        help="Danh sách COCO class ID cần giữ (VD: 0,2 cho person,car; để trống = giữ cả 80 lớp)",
    )
    args = parser.parse_args()

    id_map: Optional[Dict[int, int]] = None
    if args.keep_ids.strip():
        ids = [int(x.strip()) for x in args.keep_ids.split(",") if x.strip()]
        id_map = {orig_id: new_idx for new_idx, orig_id in enumerate(ids)}

    data_dir = Path("data")
    for sub in ("train", "val"):
        sub_dir = data_dir / sub
        if sub_dir.exists():
            shutil.rmtree(sub_dir)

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

    # Lọc các ảnh có chứa ít nhất 1 vật thể thuộc các lớp đã chọn
    valid_pairs = []
    for img_p in images:
        lbl_p = src_lbls / f"{img_p.stem}.txt"
        if not lbl_p.exists():
            continue
        if id_map is None:
            valid_pairs.append((img_p, lbl_p))
        else:
            has_target = any(
                int(float(line.split()[0])) in id_map
                for line in lbl_p.read_text(encoding="utf-8").splitlines()
                if len(line.split()) >= 5
            )
            if has_target:
                valid_pairs.append((img_p, lbl_p))

    split_idx = int(len(valid_pairs) * 0.8)
    splits = {"train": valid_pairs[:split_idx], "val": valid_pairs[split_idx:]}

    for split_name, pairs in splits.items():
        out_img_dir = data_dir / split_name / "images"
        out_lbl_dir = data_dir / split_name / "labels"
        out_img_dir.mkdir(parents=True, exist_ok=True)
        out_lbl_dir.mkdir(parents=True, exist_ok=True)
        for img_p, lbl_p in pairs:
            filter_and_copy(img_p, lbl_p, out_img_dir, out_lbl_dir, id_map)

    shutil.rmtree(extract_dir)
    n_cls = len(id_map) if id_map is not None else 80
    print(f"[DONE] Đã chuẩn bị: {len(splits['train'])} ảnh train, {len(splits['val'])} ảnh val ({n_cls} lớp) tại ./data/")


if __name__ == "__main__":
    main()
