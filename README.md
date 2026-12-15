# ML_SSD_Object Detection

Dự án xây dựng mô hình AI nhận diện vật thể kết hợp kiến trúc **SSD300 (Single Shot MultiBox Detector)** và cơ chế **Selective Kernel Networks (`arXiv:1903.06586`)** trên nền tảng PyTorch.

## Cài đặt & Chạy thử

```bash
pip install -r requirements.txt
python3 train.py --demo
```

Chạy nhận diện trên một ảnh cụ thể:

```bash
python3 detect.py --image path/to/image.jpg --weights checkpoints/best.pth --n-classes 20
```

## Nhật ký thay đổi (Changelog)

### `[v0.1.1]` - 2026-12-15
- **Changed**: Đổi tên dự án và thư mục gốc repository thành **ML_SSD_Object Detection** (`ML_SSD_Object_Detection/`).

### `[v0.1.0]` - 2026-12-15
- **Added**: Khởi tạo cấu trúc repository chuẩn Git cho mô hình `SK-SSD300`.
- **Added**: Cài đặt `SKConv` và `SKResidualBlock` theo cơ chế Split–Fuse–Select (nhánh `3×3` và `3×3 dilation=2` tương đương `5×5`) tại `src/sk_conv.py`.
- **Added**: Xây dựng kiến trúc `SKSSD300` với 6 feature maps (`38×38`, `19×19`, `10×10`, `5×5`, `3×3`, `1×1`) sinh `8.732` default boxes và `L2Normalization` tại `src/ssd300.py`.
- **Added**: Cài đặt `SSDLoss` (Smooth L1 + Hard Negative Mining tỷ lệ `3:1`) tại `src/loss.py` và bộ tiện ích `IoU`, `NMS` tại `src/utils.py`.
- **Added**: Thêm `train.py` (hỗ trợ `--demo`) và `detect.py` cho suy luận.
