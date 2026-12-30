# Bàn giao cấu trúc mới & CSV chuẩn (Miku → Shizu)

**Phạm vi:** Tái cấu trúc `ai/` thành 5 thư mục chính (`dataset/`, `models/`, `benchmark/`, `training/`, `engine/`) và chuẩn hóa nguồn CSV dùng chung cho `YOLO11-S`, `DAMO-YOLO-T`, `RT-DETRv2-S`.
**Chưa thực hiện:** Benchmark model, chạy inference checkpoint, fine-tune, hoặc gọi ESP8266 thật.

## 1. Cây thư mục `ai/`

```text
ai/
├── dataset/
│   ├── configs/classes_v1.json
│   ├── scripts/
│   │   ├── download_uvh26_assets.py
│   │   ├── download_uvh26_images.py
│   │   ├── fetch_references.py
│   │   ├── normalize_uvh26.py
│   │   ├── build_csv_dataset.py       # Nguồn chuẩn CSV + manifest
│   │   └── convert_csv_labels.py      # CSV -> YOLO & COCO
│   ├── raw/                           # (Git ignored) uvh26/, aic_hcmc_sample/
│   ├── manifests/                     # (Git ignored) repo index, selection JSON, logs
│   ├── processed/                     # (Git ignored) csv_v1/, exported_from_csv_v1/
│   ├── visual_samples/                # (Git ignored) ảnh minh họa bbox
│   └── references/                    # (Git ignored) 5 repo metadata + arXiv 2511.02563
├── models/
│   └── uvh26_mv/                      # (Git ignored) 3 checkpoint MV + configs + usage
├── benchmark/                         # Dành cho Shizu viết notebook benchmark
├── training/                          # Dành cho Shizu viết notebook fine-tuning
└── engine/
    ├── BACKEND_ADAPTER_PROPOSAL.md
    ├── scripts/mock_backend_adapter.py
    └── tests/test_backend_adapter.py
```

## 2. Trạng thái dữ liệu & CSV chuẩn (`ai/dataset/processed/csv_v1/`)

File đã tạo:
- `annotations_train.csv` — **chỉ chứa annotation của 50 ảnh train thực tế đã tải & hợp lệ** (`530` boxes).
- `annotations_val.csv` — **chỉ chứa annotation của 600 ảnh val thực tế đã tải & hợp lệ** (`6.043` boxes).
- `dataset_manifest.csv` — theo dõi đầy đủ cả ảnh **đã tải (`ready`)**, ảnh **không có đối tượng mục tiêu (`target_box_count == 0`)**, và ảnh **đã chọn nhưng chưa tải (`selected_not_downloaded`)**.
- `csv_build_summary.json` — báo cáo chi tiết đếm số ảnh/box/lỗi/leakage.

| Tập | Đã chọn (`seed=42`) | Đã tải (`ready`) | Chưa tải (`selected_not_downloaded`) | Target boxes (`ready`) | Zero-target (`ready`) | `motorcycle` | `car` | `bus` | `truck` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `train` | 3.000 | **50** | **2.950** | 530 | 2 | 285 | 174 | 36 | 35 |
| `val` | 600 | **600** | **0** | 6.043 | 18 | 3.615 | 1.639 | 379 | 410 |

> **Quan trọng:** Không báo toàn bộ 3.000 ảnh train sẵn sàng khi `2.950` ảnh chưa tồn tại trên ổ đĩa. Khi Shizu chạy fine-tuning trên Colab, tải nốt `2.950` ảnh bằng lệnh resumable bên dưới rồi chạy lại `build_csv_dataset.py` và `convert_csv_labels.py`.

## 3. Dung lượng thực tế (`D:\dev\IOT\ai\`)

- `dataset/raw/uvh26/UVH-26-Train/data`: 50 files, **163.58 MB**
- `dataset/raw/uvh26/UVH-26-Val/data`: 600 files, **1,903.79 MB**
- `dataset/raw/aic_hcmc_sample`: 3 files, **0.75 MB**
- `dataset/manifests`: 9 files, **2.15 MB**
- `dataset/visual_samples`: 19 files, **9.01 MB**
- `dataset/references`: 16 files, **0.16 MB**
- `models/uvh26_mv`: 11 files (3 checkpoints + configs + usage), **428.37 MB**
- `.venv`: 2.117 files, **31.10 MB**

## 4. Checkpoints MV đã kiểm tra SHA-256 LFS

- `ai/models/uvh26_mv/weights/YOLOv11-S/UVH-26-MV-YOLOv11-S.pt` (54.50 MB) — `12dbeb8f6fa207d19446fa652fc4313359fbec267027c8c01641004dcf1d0150`
- `ai/models/uvh26_mv/weights/DAMO-YOLO-T/UVH-26-MV-DAMO-YOLO-T.pth` (66.10 MB) — `751776e35dbd1f2ff61241910aaa70b8afee79751b3473275bdfc221ab23f5c6`
- `ai/models/uvh26_mv/weights/RT-DETRv2-S/UVH-26-MV-RT-DETRv2-S.pth` (307.74 MB) — `da733d3e3934d5d0c10766ae06f33d0d8e6845902decf507b9ef22e02c854bb1`

## 5. Lệnh chạy lại trên local hoặc Colab

```powershell
# 1. Tải nốt 2.950 ảnh train còn thiếu (resumable, bỏ qua file hợp lệ)
.\ai\.venv\Scripts\python.exe ai/dataset/scripts/download_uvh26_images.py --root ai --split train --count 3000 --seed 42 --workers 16

# 2. Tạo lại CSV chuẩn từ annotation gốc + ảnh thực tế đã tải
.\ai\.venv\Scripts\python.exe ai/dataset/scripts/build_csv_dataset.py --repo-root .

# 3. Chuyển CSV sang định dạng YOLO và/hoặc COCO
.\ai\.venv\Scripts\python.exe ai/dataset/scripts/convert_csv_labels.py --repo-root . --format both

# 4. Chạy unit test adapter Backend
.\ai\.venv\Scripts\python.exe -m unittest discover -s ai/engine/tests -p "test_*.py" -v
```

## 6. Ghi chú cho Shizu (quy trình 9 bước)

1. Dùng `ai/dataset/processed/csv_v1/` làm nguồn chuẩn chung cho `YOLO11-S`, `DAMO-YOLO-T`, `RT-DETRv2-S`.
2. Benchmark checkpoint MV trước fine-tuning trên `600` ảnh `val` tại `ai/benchmark/`.
3. Fine-tuning thử nghiệm cả 3 mô hình trên cùng dữ liệu tại `ai/training/` và so sánh `mAP@50:95`, `Delta mAP`, `FPS`, `Latency`.
4. Chọn 1 phương pháp tốt nhất trên validation, huấn luyện chính thức, tối ưu, đánh giá trên tập test độc lập, export ONNX và hoàn thiện AI Engine (`ai/engine/`).
5. Giữ nguyên hợp đồng `AI_ENGINE.md` v1.0 với Backend.
