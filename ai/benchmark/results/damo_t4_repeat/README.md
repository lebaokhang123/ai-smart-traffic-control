# DAMO-YOLO-T — đối chứng T4-only (31/12/2026)

Bộ kết quả tham khảo độc lập, không thay thế DAMO phiên T4→L4 trong benchmark chính, không thay đổi xếp hạng hoặc quyết định chọn YOLO11-S.

- GPU Tesla T4; UVH-26-MV, 3.000 train / 600 validation; seed 42, 640, batch 16, 30 epoch.
- Train và đánh giá đủ 30/30 checkpoint, checkpoint được chọn epoch 30, SHA-256 khớp manifest.
- mAP50–95: 72,876%; mAP50: 88,277%; Precision: 55,38%; Recall: 93,456%; F1: 69,209%.
- MAE đếm xe: 6,270 xe/ảnh; latency p95: 105,223 ms; FPS GPU: 12,386; thời gian train 479,09 phút.
- Kết quả là validation đã dùng để chọn checkpoint, không phải test độc lập; không kết luận tốc độ trên phần cứng triển khai.

## Tài liệu minh chứng

- [Result](damoyolo_t_result.json) · [Summary](damoyolo_t_summary.csv) · [History](damoyolo_t_history.csv) · [Protocol](protocol.json).
- [Learning curves](figures/learning_curves.png) · [Confusion matrix](figures/confusion_matrix.png) · [Per-class metrics](figures/per_class_metrics.png) · [PR curve](figures/pr_curve_iou50.png) · [Manifest ảnh minh chứng](figures/visuals_manifest.json).

Nguồn validation: [UVH-26-MV](https://huggingface.co/datasets/iisc-aim/UVH-26), IISc, CC BY 4.0; ảnh minh chứng được bổ sung khung ground truth và prediction. Notebook/checkpoint lưu riêng, không đưa lên GitHub public.
