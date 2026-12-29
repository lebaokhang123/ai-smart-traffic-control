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
| `configs/` | Cấu hình AI có thể chia sẻ |
| `notebooks/` | Notebook đã xóa output và thông tin nhạy cảm trước khi commit |
| `scripts/`, `src/`, `tests/` | Công cụ, mã nguồn và kiểm thử AI |
| `data/`, `weights/`, `outputs/` | Dữ liệu, checkpoint và kết quả giữ trong workspace |
| `.venv/`, `.cache/` | Môi trường Python và cache cục bộ |

## Git workflow

- Phát triển trên `feature/ai-review` từ `develop`. `feature/ai-approved` giữ mốc AI đã được nghiệm thu. Daddy quyết định việc chuyển nội dung giữa các nhánh.
- `ai/.gitignore` bảo vệ các tệp sinh ra trong module AI. Giữ ghi chú nội bộ và bản tài liệu riêng ngoài commit bằng `.git/info/exclude` của clone. Kiểm tra cả `git diff --cached --name-only` và `git ls-files` trước khi commit.
- Mẫu HTTP trong đặc tả là dữ liệu giả lập. Mapping hướng sang A/B và điểm nối với Backend cần được thống nhất ở D01.
