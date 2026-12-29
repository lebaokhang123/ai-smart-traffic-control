# Bàn giao dữ liệu AI D01–D02 (Miku → Shizu)

**Phạm vi:** Chuẩn bị dữ liệu, checkpoint, tài liệu tham khảo và đề xuất adapter Backend cho D03 (benchmark) và D05 (fine-tune).  
**Chưa thực hiện:** Benchmark model, chạy inference checkpoint, fine-tune, hoặc gọi ESP8266 thật.

## 1. Nguồn tài nguyên & phiên bản đã khóa

| Tài nguyên | Nguồn | Revision / Phiên bản | Vị trí local (trong `D:\dev\IOT`) |
|---|---|---|---|
| Dataset UVH-26-MV (CC-BY-4.0) | https://huggingface.co/datasets/iisc-aim/UVH-26 | `59f82c57821e8a54dc40bc1f42e83909dbad0b70` | `ai/data/raw/uvh26/` |
| Model repo UVH-26 | https://huggingface.co/iisc-aim/UVH-26 | `4a22412775adb6f97f22735647afee976b4638a0` | `ai/weights/uvh26_mv/` |
| AIC HCMC 2020 (tham khảo) | https://github.com/hcmcaic/ai-challenge-2020 | `362e6c6eda3f` (chỉ tải mẫu ROI JSON/PNG) | `ai/data/raw/aic_hcmc_sample/` |
| `ultralytics/ultralytics` | GitHub (AGPL-3.0) | `26684a6238c1` (metadata) | `ai/references/ultralytics/` |
| `tinyvision/damo-yolo` | GitHub (Apache-2.0) | `319572eef367` (metadata) | `ai/references/damo-yolo/` |
| `lyuwenyu/RT-DETR` | GitHub (Apache-2.0) | `0e359ab88213` (metadata) | `ai/references/RT-DETR/` |
| `FoundationVision/ByteTrack` | GitHub (MIT) | `d1bf0191adff` (metadata) | `ai/references/ByteTrack/` |
| Paper UVH-26 | https://arxiv.org/abs/2511.02563 | metadata XML | `ai/references/arxiv_2511_02563/` |

> **Lưu ý:** Toàn bộ `ai/data/*`, `ai/weights/*`, `ai/outputs/*`, `ai/references/*`, `ai/.cache/*` đều bị Git ignore và **không** được commit lên GitHub.

## 2. Checkpoint MV đã tải & kiểm tra SHA-256 LFS

Chỉ tải đúng 3 ứng viên benchmark (không tải biến thể X/L):

| Model | File | Dung lượng | SHA-256 (khớp LFS) |
|---|---|---:|---|
| YOLO11-S | `ai/weights/uvh26_mv/weights/YOLOv11-S/UVH-26-MV-YOLOv11-S.pt` | 54.50 MB | `12dbeb8f6fa207d19446fa652fc4313359fbec267027c8c01641004dcf1d0150` |
| DAMO-YOLO-T | `ai/weights/uvh26_mv/weights/DAMO-YOLO-T/UVH-26-MV-DAMO-YOLO-T.pth` | 66.10 MB | `751776e35dbd1f2ff61241910aaa70b8afee79751b3473275bdfc221ab23f5c6` |
| RT-DETRv2-S | `ai/weights/uvh26_mv/weights/RT-DETRv2-S/UVH-26-MV-RT-DETRv2-S.pth` | 307.74 MB | `da733d3e3934d5d0c10766ae06f33d0d8e6845902decf507b9ef22e02c854bb1` |

Cấu hình gốc, `uvh_classes.txt` và 3 script `usage/inference_*.py` đi kèm nằm tại `ai/weights/uvh26_mv/configs/` và `ai/weights/uvh26_mv/usage/`.

> **Chi tiết quan trọng về tên lớp:** Dataset JSON và `uvh_classes.txt` dùng tên **`Others`** (ID 14), trong khi README của dataset card ghi `Other`. Script `normalize_uvh26.py` ánh xạ chặt chẽ theo tên `categories` thực tế trong file COCO JSON.

## 3. Trạng thái dữ liệu local hiện có & thống kê chuẩn hóa

Đã tải và chuẩn hóa xong trên `D:\dev\IOT` (0 lỗi ảnh, 0 bbox lỗi, 0 trùng SHA-256/filename giữa train và val):

| Tập | Ảnh hợp lệ | Dung lượng raw | Target boxes | `motorcycle` | `car` | `bus` | `truck` | Out-of-scope boxes | Zero-target (có OOS) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `train` (pilot đã tải) | 50 | 163.58 MB | 530 | 285 | 174 | 36 | 35 | 151 | 2 (2) |
| `val` (tập con benchmark) | 600 | 1,903.79 MB | 6,043 | 3,615 | 1,639 | 379 | 410 | 1,802 | 18 (18) |

> Danh sách lựa chọn tái lập được cho **3.000 ảnh train** (`seed=42`) đã tạo sẵn tại `ai/data/manifests/uvh26_mv_train_selection_n3000_s42.json`. Với dung lượng trung bình **~3.2 MB/ảnh** (~9.6 GB cho 3.000 ảnh) và tốc độ local ~1.5 ảnh/s (~32 phút), khuyến nghị tải thẳng 3.000 ảnh train trên Colab hoặc chạy lệnh resumable ở mục 5 trên máy local.

### Dung lượng thực tế trong `D:\dev\IOT\ai\`

- `data/raw/uvh26/UVH-26-Train/data`: 50 files, **163.58 MB**
- `data/raw/uvh26/UVH-26-Val/data`: 600 files, **1,903.79 MB**
- `data/raw/aic_hcmc_sample`: 3 files, **0.75 MB**
- `weights/uvh26_mv`: 11 files (3 checkpoints + configs + usage), **428.37 MB**
- `outputs/visual_samples`: 18 files, **9.01 MB**
- `references`: 15 files, **0.16 MB**
- `.venv`: **31.10 MB**

## 4. Cấu trúc dữ liệu đã chuẩn hóa

```text
ai/
├── configs/
│   └── classes_v1.json                    # Ánh xạ 14 lớp UVH-26 -> 4 lớp mục tiêu
├── data/
│   ├── manifests/                         # Repo index, selection JSON, download logs, manifest CSV
│   ├── raw/
│   │   ├── uvh26/                         # Nguyên bản COCO MV JSON + ảnh PNG theo shard HF
│   │   └── aic_hcmc_sample/               # Chỉ mẫu ROI JSON/PNG từ GitHub
│   └── processed/
│       └── uvh26_mv_4cls_v1/
│           ├── annotations/
│           │   ├── instances_train_4cls.json
│           │   └── instances_val_4cls.json
│           ├── images/{train,val}/        # Hardlink từ raw (không tốn thêm dung lượng)
│           ├── labels/{train,val}/        # Định dạng YOLO (0..3)
│           ├── data.yaml                  # Cấu hình dataset YOLO
│           └── dataset_stats.json         # Thống kê lớp, lỗi, out-of-scope, leakage check
└── outputs/
    └── visual_samples/                    # Ảnh minh họa bbox kiểm tra trực quan
```

Ánh xạ 4 lớp mục tiêu (`ai/configs/classes_v1.json`):
- `0: motorcycle` ← `Two-wheeler`
- `1: car` ← `Hatchback`, `Sedan`, `SUV`, `MUV`, `Van`
- `2: bus` ← `Bus`, `Mini-bus`
- `3: truck` ← `Truck`
- Ngoài phạm vi (ghi thống kê riêng, **không** gộp vào target): `Three-wheeler`, `LCV`, `Tempo-traveller`, `Bicycle`, `Others`.

## 4. Lệnh tải lại, mở rộng và chuẩn hóa (Resumable)

Tất cả lệnh chạy từ root `D:\dev\IOT` bằng PowerShell:

```powershell
# 1. Tải lại annotations MV và 3 checkpoint (tự bỏ qua file hợp lệ)
.\ai\.venv\Scripts\python.exe ai/scripts/download_uvh26_assets.py --root ai

# 2. Tải ảnh UVH-26 theo seed cố định (khuyến nghị 3000 train / 600 val)
.\ai\.venv\Scripts\python.exe ai/scripts/download_uvh26_images.py --root ai --split val --count 600 --seed 42 --workers 16
.\ai\.venv\Scripts\python.exe ai/scripts/download_uvh26_images.py --root ai --split train --count 3000 --seed 42 --workers 16

# 3. Chuẩn hóa sang COCO 4 lớp + YOLO + manifest + thống kê + ảnh minh họa
.\ai\.venv\Scripts\python.exe ai/scripts/normalize_uvh26.py `
  --root ai `
  --train-selection ai/data/manifests/uvh26_mv_train_selection_n3000_s42.json `
  --val-selection ai/data/manifests/uvh26_mv_val_selection_n600_s42.json `
  --mapping ai/configs/classes_v1.json `
  --seed 42

# 4. Chạy unit test mock adapter Backend
.\ai\.venv\Scripts\python.exe -m unittest discover -s ai/tests -p "test_*.py" -v
```

## 5. Hướng dẫn đưa dữ liệu lên Google Colab (không push lên GitHub)

**Cách khuyến nghị (nhanh nhất, không upload 10+ GB từ máy local):**
1. Upload chỉ thư mục nhỏ `ai/data/manifests/` (các file selection JSON) và `ai/configs/classes_v1.json` cùng `ai/scripts/` lên Google Drive (hoặc clone nhánh `feature/ai-review` để lấy scripts/configs).
2. Trên Colab, chạy `download_uvh26_assets.py` và `download_uvh26_images.py` trực tiếp từ Hugging Face (băng thông datacenter Colab tải rất nhanh), rồi chạy `normalize_uvh26.py`.
3. Cập nhật trường `path:` trong `data.yaml` sang đường dẫn thực tế trên Colab (`/content/...` hoặc `/content/drive/MyDrive/...`).
4. Lưu checkpoint `best` và `last` ra Google Drive sau mỗi epoch để tránh mất dữ liệu khi rớt phiên.

**Lưu ý khi dùng tập dữ liệu trên Colab:**
- Không dùng `UVH-26-ST-*.json` như dữ liệu độc lập (cùng ảnh với MV).
- Không coi `val` công khai là tập gold 400 ảnh của paper UVH-26.
- `dataset_stats.json` ghi rõ số đối tượng ngoài phạm vi (`Three-wheeler`, `LCV`, ...). Cần cân nhắc khi đánh giá độ chính xác/false positive trên cảnh đường Ấn Độ.

## 6. Giới hạn & việc cần Daddy / nhóm Backend hỗ trợ

1. **UVH-26 công khai thiếu `camera_id` / `video_id`**: Đã tách theo split chính thức và kiểm tra trùng SHA-256/filename, nhưng chưa thể đảm bảo loại bỏ hoàn toàn frame gần trùng giữa các góc camera.
2. **AIC HCMC 2020**: `hcmcaic/ai-challenge-2020` chỉ chứa polygon ROI/MOI (không có bbox hay ground truth count); `hungkhoi/vehicle-counting-aic-hcmc-2020` trên Kaggle (~2.93 GB) có `licenseName: "Unknown"` và toàn ảnh `cam_01_*.jpg`. **Đề xuất:** Thu clip điện thoại đúng góc demo/sa bàn rồi gán bbox và đếm tay cho tập val/test Việt Nam thực tế.
3. **Adapter Backend**: Đọc [ai/BACKEND_ADAPTER_PROPOSAL.md](BACKEND_ADAPTER_PROPOSAL.md) để chốt 6 câu hỏi với nhóm Backend (mất quan sát, `MAX_CARS = 40`, ánh xạ `a`/`b`, `uncalibrated`, tần suất, phiên bản).
4. **Quyền Git**: Mọi file lớn và tài liệu nội bộ (`AGENTS.md`, `docs/TECHNICAL.md`, `docs/TASKS.md`) đã được bảo vệ khỏi Git.
