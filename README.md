# ML_SSD_Object Detection

Dự án xây dựng mô hình AI nhận diện vật thể kết hợp kiến trúc **SSD300 (Single Shot MultiBox Detector)** và cơ chế **Selective Kernel Networks (`arXiv:1903.06586`)** trên nền tảng PyTorch, sử dụng mặc định backbone **ResNet-50 Pretrained ImageNet + SKConv** (`sk_resnet50`) cùng hỗ trợ Mixed Precision (FP16) cho dữ liệu lớn.

## Cấu trúc thư mục

```text
ML_SSD_Object_Detection/
├── README.md                # Tài liệu hướng dẫn & nhật ký thay đổi (Changelog)
├── requirements.txt         # Danh sách thư viện cần thiết
├── .gitignore               # Loại trừ weights, dataset, cache; giữ lại reports & ảnh demo
├── prepare_sample_data.py   # Tự động tải & chia bộ dữ liệu mẫu COCO128 (~7MB)
├── prepare_voc_animals.py   # Tải Pascal VOC 2007 (+ tùy chọn 2012) & lọc 6 loài động vật
├── train.py                 # Huấn luyện (tự tách thư mục runs/expNNN_..., eval cuối kỳ, báo cáo)
├── eval.py                  # Đánh giá mAP@0.5 từng lớp & xuất biểu đồ cột
├── detect.py                # Suy luận trên 1 ảnh hoặc cả thư mục, tự lưu vào detections/
├── runs/                    # Tự động sinh theo từng lượt chạy: exp001_v0.7.0_YYYYMMDD_HHMM/
│   └── exp001_v0.7.0_.../
│       ├── checkpoints/     # best.pth, last.pth, resume_state.pth (không đẩy lên GitHub)
│       ├── reports/         # history.csv, training_curves.png, eval_results.csv, per_class_ap.png, run_summary.txt
│       └── detections/      # Ảnh minh họa kết quả nhận diện (*_det.jpg)
└── src/
    ├── __init__.py          # Khai báo __version__ và exports
    ├── dataset.py           # Dataset loader chuẩn Pascal VOC & YOLO + Augmentation
    ├── sk_conv.py           # Khối Selective Kernel (Split -> Fuse -> Select)
    ├── ssd300.py            # SKResNet50SSD300 (Pretrained) & SKVGG16SSD300
    ├── loss.py              # SSDLoss (Smooth L1 + Cross-Entropy & Hard Negative Mining)
    └── utils.py             # Xử lý bounding box, mã hóa/giải mã, IoU và NMS
```

## Cài đặt & Huấn luyện

```bash
pip install -r requirements.txt
python train.py --demo
```

Chuẩn bị dữ liệu 6 loài động vật (thêm `--include-voc2012` nếu muốn gộp cả VOC 2007 + 2012):

```bash
python prepare_voc_animals.py --include-voc2012
```

Huấn luyện (tự động tạo thư mục riêng trong `runs/`, chấm `eval` cuối kỳ cho `best.pth` và xuất sẵn 6 ảnh mẫu vào `detections/`):

```bash
python train.py --data-dir ./data/train --val-dir ./data/val --format voc --classes bird,cat,cow,dog,horse,sheep --epochs 40 --batch-size 16
```

Huấn luyện tiếp từ checkpoint có sẵn (kèm `--freeze-bn` nếu muốn giữ ổn định BatchNorm khi fine-tune):

```bash
python train.py --data-dir ./data/train --val-dir ./data/val --format voc --classes bird,cat,cow,dog,horse,sheep --resume checkpoints_v060/best.pth --epochs 30 --lr 5e-5 --batch-size 16 --freeze-bn
```

Chạy nhận diện trên 1 ảnh hoặc cả thư mục (tự động lưu vào `detections/` nằm ngay cạnh `checkpoints/` và `reports/`):

```bash
python detect.py --image path/to/images_or_file --weights runs/exp001_v0.7.0_.../checkpoints/best.pth --classes bird,cat,cow,dog,horse,sheep --conf 0.30
```

## Nhật ký thay đổi (Changelog)

### `[v0.7.0]` - 2026-12-16
- **Added**: Tự động quản lý thực nghiệm theo từng lượt chạy trong `runs/expNNN_v0.7.0_YYYYMMDD_HHMM/` (chứa đủ `checkpoints/`, `reports/`, `detections/`), không còn phải đổi tay `--save-dir` / `--report-dir` và không ghi đè kết quả cũ.
- **Added**: `train.py` tự động chạy `eval` cuối kỳ trên `best.pth`, xuất `eval_results.csv`, biểu đồ cột `per_class_ap.png`, hồ sơ `run_summary.txt`, và tự chạy `detect` mẫu (`--detect-samples 6`) vào `detections/`.
- **Added**: Thêm tùy chọn `--freeze-bn` trong `train.py` để giữ cố định thống kê `BatchNorm` khi fine-tune bằng `--resume`.
- **Updated**: `detect.py` hỗ trợ đầu vào là **1 ảnh hoặc cả thư mục** (`--limit`), tự động lưu ảnh kết quả `<ten_anh>_det.jpg` vào thư mục `detections/` cùng cấp với `checkpoints/` và `reports/`.
- **Updated**: Cập nhật `.gitignore` bỏ qua file `.pth` nặng trong `runs/**/checkpoints/` nhưng giữ lại `reports/` và `detections/` để đồng bộ minh chứng báo cáo lên GitHub.

### `[v0.6.0]` - 2026-12-16
- **Added**: Hỗ trợ `--resume` (nạp cả `best.pth` thuần lẫn `resume_state.pth` đầy đủ `optimizer/scheduler/epoch`) và `--reset-lr` trong `train.py` để tiếp tục huấn luyện trên bất kỳ máy nào.
- **Added**: Tự động lưu minh chứng báo cáo tại `reports/history.csv` và vẽ biểu đồ `reports/training_curves.png` (Loss & Val mAP@0.5) trong `train.py`; thêm `matplotlib>=3.7.0` vào `requirements.txt`.
- **Added**: Thêm tùy chọn `--include-voc2012` trong `prepare_voc_animals.py` để tải và gộp thêm **Pascal VOC 2012** (~1.9 GB), nâng tập dữ liệu lên ~3.500–4.000+ ảnh động vật.
- **Updated**: Bổ sung **Random Zoom-Out** và tinh chỉnh độ bão hòa màu (`Color`) trong `src/dataset.py` giúp SSD300 nhận diện vật thể nhỏ tốt hơn và giảm overfitting.

### `[v0.5.1]` - 2026-12-16
- **Fixed**: Bật `ImageFile.LOAD_TRUNCATED_IMAGES = True` trong `src/dataset.py` để tránh lỗi `OSError: image file is truncated` khi gặp ảnh JPEG bị thiếu vài byte cuối trong quá trình huấn luyện và đánh giá.

### `[v0.5.0]` - 2026-12-16
- **Added**: Thêm `prepare_voc_animals.py` tự động tải **Pascal VOC 2007** (~439 MB), lọc 6 loài động vật (`bird, cat, cow, dog, horse, sheep` — hơn 1.300+ ảnh) và chia sẵn vào `data/train` và `data/val` theo chuẩn VOC XML.
- **Updated**: Bổ sung `*.tar` vào `.gitignore` để tránh đẩy nhầm tệp nén dữ liệu lên GitHub.

### `[v0.4.1]` - 2026-12-16
- **Updated**: Nâng cấp `prepare_sample_data.py` hỗ trợ tùy chọn `--keep-ids` (ví dụ `--keep-ids 0,2` để lọc riêng lớp `person,car` và loại bỏ ảnh không liên quan), giúp mô hình tập trung ít lớp và đạt `mAP` cao hơn hẳn.

### `[v0.4.0]` - 2026-12-16
- **Added**: Thêm kiến trúc **`SKResNet50SSD300`** trong `src/ssd300.py` sử dụng backbone **ResNet-50 Pretrained ImageNet** (`ResNet50_Weights.DEFAULT`) kết hợp `SKResidualBlock` (Split–Fuse–Select) và `L2Normalization`, giúp hội tụ nhanh và đạt `mAP` cao trên tập dữ liệu lớn.
- **Updated**: Nâng cấp `train.py` dùng `AdamW`, **Mixed Precision (`AMP FP16`)** tự động trên GPU CUDA (giảm VRAM, tăng tốc train trên GTX 1060 6GB), và tùy chọn `--val-dir` để đánh giá `mAP@0.5` định kỳ và lưu `best.pth` theo `mAP` cao nhất.
- **Updated**: Cập nhật `eval.py` và `detect.py` hỗ trợ chọn `--backbone sk_resnet50 | sk_vgg16`.
- **Fixed**: Sửa cảnh báo `TypedStorage is deprecated` trong `src/dataset.py` và `src/utils.py` bằng `torch.frombuffer`.

### `[v0.3.1]` - 2026-12-15
- **Added**: Thêm `prepare_sample_data.py` tự động tải bộ dữ liệu mẫu **COCO128** (~7MB) và chia sẵn thành `data/train` và `data/val` theo chuẩn YOLO.

### `[v0.3.0]` - 2026-12-15
- **Added**: Thêm `eval.py` để tính **mAP@0.5** (Average Precision từng lớp và trung bình toàn bộ lớp theo chuẩn all-point interpolation) trên tập validation/test.

### `[v0.2.0]` - 2026-12-15
- **Added**: Thêm `src/dataset.py` hỗ trợ nạp dữ liệu thật theo 2 chuẩn phổ biến **Pascal VOC XML** (`VOCDetectionDataset`) và **YOLO txt** (`YOLODetectionDataset`), kèm tăng cường dữ liệu đồng bộ bounding box (lật ngang, chỉnh sáng/tương phản).
- **Updated**: Nâng cấp `train.py` hỗ trợ huấn luyện nhiều epoch với `DataLoader`, `CosineAnnealingLR` và tự động lưu `checkpoints/best.pth` và `checkpoints/last.pth`.
- **Updated**: Bổ sung tùy chọn `--output` và `--classes` trong `detect.py` để vẽ trực tiếp bounding box, tên lớp và độ tin cậy lên ảnh.

### `[v0.1.1]` - 2026-12-15
- **Changed**: Đổi tên dự án và thư mục gốc repository thành **ML_SSD_Object Detection** (`ML_SSD_Object_Detection/`).

### `[v0.1.0]` - 2026-12-15
- **Added**: Khởi tạo cấu trúc repository chuẩn Git cho mô hình `SK-SSD300`.
- **Added**: Cài đặt `SKConv` và `SKResidualBlock` theo cơ chế Split–Fuse–Select (nhánh `3×3` và `3×3 dilation=2` tương đương `5×5`) tại `src/sk_conv.py`.
- **Added**: Xây dựng kiến trúc `SKSSD300` với 6 feature maps (`38×38`, `19×19`, `10×10`, `5×5`, `3×3`, `1×1`) sinh `8.732` default boxes và `L2Normalization` tại `src/ssd300.py`.
- **Added**: Cài đặt `SSDLoss` (Smooth L1 + Cross-Entropy & Hard Negative Mining tỷ lệ `3:1`) tại `src/loss.py` và bộ tiện ích `IoU`, `NMS` tại `src/utils.py`.
- **Added**: Thêm `train.py` (hỗ trợ `--demo`) và `detect.py` cho suy luận.
