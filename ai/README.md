# Smart Traffic AI

[Đặc tả tích hợp AI Engine](../AI_ENGINE.md) mô tả đầu vào và JSON quan sát theo hướng. D00 chuẩn bị workspace và Python. Pipeline dự kiến dùng UVH-26-MV và dữ liệu bổ sung AIC HCMC 2020, so sánh YOLO11-S, DAMO-YOLO-T và RT-DETRv2-S, dùng ByteTrack với ROI và xuất detector ONNX. Huấn luyện dự kiến dùng Colab, Kaggle dự phòng. Backend quyết định pha và thời lượng đèn, ESP8266 thực thi.

## Môi trường local

Chạy từ thư mục gốc repository bằng PowerShell. D00 đã kiểm tra với Python 3.11.

```powershell
python -m venv ai/.venv
$env:PIP_CACHE_DIR = Join-Path $PWD 'ai/.cache/pip'
.\ai\.venv\Scripts\python.exe -m pip install -r ai/requirements.txt
.\ai\.venv\Scripts\python.exe -m pip check
```

| Thư mục | Nội dung |
|---|---|
| `configs/` | Cấu hình AI có thể chia sẻ (`classes_v1.json`) |
| `notebooks/` | Notebook đã xóa output và thông tin nhạy cảm trước khi commit |
| `scripts/`, `src/`, `tests/` | Công cụ tải/chuẩn hóa dữ liệu, mã nguồn và kiểm thử AI |
| `data/`, `weights/`, `outputs/`, `references/` | Dữ liệu, checkpoint, kết quả và tài liệu tham khảo giữ cục bộ (Git ignored) |
| `.venv/`, `.cache/` | Môi trường Python và cache cục bộ |

## Tài liệu D01–D02

- [Bàn giao dữ liệu cho Shizu](HANDOFF_D01_D02.md)
- [Đề xuất adapter tương thích Backend](BACKEND_ADAPTER_PROPOSAL.md)

## Git workflow

- Phát triển trên `feature/ai-review` từ `develop`. `feature/ai-approved` giữ mốc AI đã được nghiệm thu. Daddy quyết định việc chuyển nội dung giữa các nhánh.
- `ai/.gitignore` bảo vệ các tệp sinh ra trong module AI. Giữ ghi chú nội bộ và bản tài liệu riêng ngoài commit bằng `.git/info/exclude` của clone. Kiểm tra cả `git diff --cached --name-only` và `git ls-files` trước khi commit.
- Mẫu HTTP trong đặc tả là dữ liệu giả lập. Mapping hướng sang A/B và điểm nối với Backend cần được thống nhất ở D01.
