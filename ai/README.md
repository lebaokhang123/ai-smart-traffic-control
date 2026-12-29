# Smart Traffic AI

[Đặc tả tích hợp AI Engine](../AI_ENGINE.md) mô tả đầu vào và JSON quan sát theo hướng. Phần AI được tổ chức gọn thành **5 thư mục chính**, dùng nguồn nhãn CSV chuẩn chung cho cả 3 mô hình (`YOLO11-S`, `DAMO-YOLO-T`, `RT-DETRv2-S`).

## Cấu trúc thư mục

```text
ai/
├── dataset/        # Config lớp, scripts tải/chuẩn hóa CSV, dữ liệu raw/processed/manifests (Git ignored)
├── models/         # Checkpoints UVH-26-MV & config gốc (Git ignored)
├── benchmark/      # Notebook & kết quả benchmark trước/sau fine-tuning
├── training/       # Notebook, cấu hình & tối ưu fine-tuning
├── engine/         # Đề xuất adapter Backend, mock scripts & unit tests
├── .venv/          # Môi trường Python cục bộ (Git ignored)
└── .cache/, .tmp/  # Cache cục bộ (Git ignored)
```

## Môi trường local

```powershell
python -m venv ai/.venv
$env:PIP_CACHE_DIR = Join-Path $PWD 'ai/.cache/pip'
.\ai\.venv\Scripts\python.exe -m pip install -r ai/requirements.txt
.\ai\.venv\Scripts\python.exe -m pip check
```

## Tài liệu bàn giao

- [Bàn giao dữ liệu & cấu trúc mới cho Shizu](HANDOFF_D01_D02.md)
- [Đề xuất adapter tương thích Backend](engine/BACKEND_ADAPTER_PROPOSAL.md)
- [Benchmark](benchmark/README.md) · [Training](training/README.md) · [Models](models/README.md)
