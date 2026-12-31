# Tam phái tỷ võ | AI Benchmark

Ba mô hình YOLO11-S, DAMO-YOLO-T và RT-DETRv2-S đã được so sánh trên **UVH-26-MV**, chung 3000 ảnh train, 600 ảnh validation, seed 42, 640 và 30 epoch. Kết quả DAMO T4→L4 là mốc đã nghiệm thu; thí nghiệm T4-only đã hoàn tất 30/30 epoch và đánh giá checkpoint; [đối chứng T4 mới](results/damo_t4_repeat/README.md), dữ liệu lần cũ giữ nguyên.

- [Bảng kết quả](results/comparison_report/all_models_comparison.csv) · [Xếp hạng](results/comparison_report/final_ranking_recommendation.csv).
- [Biểu đồ](results/comparison_report/) · [Minh chứng validation](results/evidence/README.md).
- [Số liệu và manifest ONNX triển khai](results/deployment/).
- [AI README](../README.md) giải thích lựa chọn YOLO11-S, giới hạn benchmark và cách chạy demo.

Dataset, code chuẩn bị dữ liệu, notebook train và trọng số được lưu riêng bởi người phụ trách AI. GitHub giữ kết quả và bằng chứng phục vụ bàn giao, không chứa các file train. Các ảnh validation không phải tập kiểm thử độc lập.

Nguồn checkpoint gốc: [AIM @ IISc UVH-26](https://huggingface.co/iisc-aim/UVH-26). SHA-256 của ba file gốc đã tải để làm thí nghiệm:
- `UVH-26-MV-YOLOv11-S.pt`: `12dbeb8f6fa207d19446fa652fc4313359fbec267027c8c01641004dcf1d0150`
- `UVH-26-MV-DAMO-YOLO-T.pth`: `751776e35dbd1f2ff61241910aaa70b8afee79751b3473275bdfc221ab23f5c6`
- `UVH-26-MV-RT-DETRv2-S.pth`: `da733d3e3934d5d0c10766ae06f33d0d8e6845902decf507b9ef22e02c854bb1`
