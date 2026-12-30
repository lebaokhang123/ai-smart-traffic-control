# AI Benchmark (`ai/benchmark/`)

Khu vực dành cho Shizu thực hiện:
1. Benchmark checkpoint UVH-26-MV trước fine-tuning (`YOLO11-S`, `DAMO-YOLO-T`, `RT-DETRv2-S`) trên cùng nguồn CSV chuẩn (`ai/dataset/processed/csv_v1/`).
2. So sánh với kết quả sau fine-tuning thử nghiệm bằng `mAP@50:95`, `Delta mAP`, `AP motorcycle`, `FPS` và `Latency` (`p50`/`p95`).
3. Lưu notebook và báo cáo kết quả; bỏ qua output nặng trong `outputs/` qua `ai/.gitignore`.
