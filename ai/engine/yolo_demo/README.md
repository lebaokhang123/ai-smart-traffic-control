# Thiên Lôi | Demo YOLO11-S

Demo xem ảnh/video local trên Python 3.11 và CPU, không train, không API trả phí.

1. Nhận file `yolo11s_fp32_640.onnx` cùng `yolo11s_fp32_640.manifest.json` từ người phụ trách AI; kiểm SHA-256 theo [manifest](../../benchmark/results/deployment/yolo11s_fp32_640.manifest.json). Đặt vào `ai/benchmark/outputs/yolo11s_demo/` tại root dự án. Trọng số không có trong preview public khi điều kiện phân phối chưa được chốt.
2. Từ root repo, tạo venv và chạy:

```powershell
python -m venv ai/.venv
.\ai\.venv\Scripts\python.exe -m pip install -r ai/engine/yolo_demo/requirements-demo.txt
.\ai\.venv\Scripts\python.exe -m ai.engine.yolo_demo.serve --port 8765
```

3. Mở http://127.0.0.1:8765/, tải ảnh hoặc MP4. Số xe là số hiện diện từng frame; ROI tùy camera, chưa hiệu chỉnh thì không suy ra mật độ. Không dùng demo để điều khiển đèn trực tiếp.

Xem [AI README](../../README.md) để biết benchmark, cách ghép Backend và giới hạn đã kiểm chứng.
