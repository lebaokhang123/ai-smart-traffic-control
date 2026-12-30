# AI Training (`ai/training/`)

Khu vực dành cho Shizu thực hiện:
1. Fine-tuning thử nghiệm cả 3 phương pháp (`YOLO11-S`, `DAMO-YOLO-T`, `RT-DETRv2-S`) trên cùng tập dữ liệu CSV đã chuẩn hóa (`ai/dataset/processed/csv_v1/`).
2. Chọn một phương pháp tốt nhất trên tập validation.
3. Huấn luyện chính thức, tối ưu phương pháp đã chọn và đánh giá trên tập test độc lập.
4. Lưu checkpoint `best`/`last` và log trong `checkpoints/` hoặc `outputs/` (Git ignored).
