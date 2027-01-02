# ⚡ THIÊN LÔI AI ENGINE | Smart Traffic

> Thiện căn ở tại lòng ta,
> Chữ Tâm kia mới bằng ba chữ tài.
> — Nguyễn Du, [Truyện Kiều, bản Liễu Văn Đường (1871)](https://vi.wikisource.org/wiki/Truyện_Kiều_(bản_Liễu_Văn_Ðường_1871))

**Bản preview – 30/12/2026.** Ba môn phái đã giao đấu trên cùng một võ đài. Không lấy danh tiếng làm thước đo: đếm đúng xe, xử lý đủ nhanh và có bằng chứng mới là chân truyền.

## 1. Khai thiên lập trận | Kiến trúc

```text
Camera/điện thoại → Web/Backend → AI Engine (máy tính)
                                  ├─ YOLO11-S ONNX: phát hiện 4 lớp
                                  └─ ROI: số xe hiện diện theo hướng
                   Backend ← quan sát còn hiệu lực
                      └─ điều phối đèn → ESP8266 → sa bàn
```

AI **không điều khiển GPIO, không quyết định pha đèn**. Backend chịu trách nhiệm điều phối và xử lý mất quan sát; ESP8266 thực thi lệnh trên sa bàn. Chưa nghiệm thu camera thật + Backend + ESP như một hệ thống hoàn chỉnh.

## 2. Tam phái tỷ võ | Benchmark

Chung bộ UVH-26-MV (3000 ảnh train, 600 ảnh validation), seed 42, kích thước 640, 30 epoch, quy đổi 4 lớp: motorcycle, car, bus, truck. Dùng cùng evaluator cho số liệu cuối. Các FPS dưới đây đo trên GPU khác nhau nên **không** dùng làm kết luận trực tiếp về tốc độ trên máy triển khai.

| Mô hình | mAP50–95 trước → sau | F1 sau | MAE (xe/ảnh) ↓ | FPS GPU ↑ |
|---|---:|---:|---:|---:|
| YOLO11-S (T4) | 55.32% → 69.31% | **77.94%** | **2.103** | 14.276 |
| DAMO-YOLO-T (T4→L4) | 68.12% → 72.61% | 69.27% | 6.558 | 14.398 |
| RT-DETRv2-S (T4) | 77.92% → **77.82%** | 72.25% | 5.515 | 9.619 |

Chọn **YOLO11-S** làm ứng viên triển khai theo mục tiêu đếm xe: F1 cao nhất, MAE thấp nhất và artifact nhẹ nhất trong ba phương án. RT-DETRv2-S đứng đầu mAP và điểm tổng hợp của báo cáo benchmark; không phải mô hình kém. DAMO có recall cao nhưng sai số đếm lớn hơn ở ngưỡng vận hành. DAMO T4-only đã hoàn tất và lưu riêng để tham khảo ([minh chứng](benchmark/results/damo_t4_repeat/README.md)); benchmark chính vẫn dùng DAMO phiên T4→L4. Với YOLO, cải thiện baseline gồm cả hiệu chỉnh BatchNorm trước fine-tuning; không quy toàn bộ mức tăng cho riêng training. Tập validation dùng chọn checkpoint, không phải tập kiểm thử độc lập.

**Minh chứng tỷ võ:** [Bảng đầy đủ](benchmark/results/comparison_report/all_models_comparison.csv) · [Xếp hạng](benchmark/results/comparison_report/final_ranking_recommendation.csv) · [Learning curves](benchmark/results/comparison_report/01_learning_curves.png) · [mAP trước/sau](benchmark/results/comparison_report/02_map_before_after_finetune.png) · [MAE](benchmark/results/comparison_report/04_counting_mae.png) · [PR curves](benchmark/results/comparison_report/06_precision_recall_curves.png) · [Accuracy/speed](benchmark/results/comparison_report/07_accuracy_vs_speed.png).

## 3. Lôi pháp xuất thế | ONNX và demo

Model đã xuất: FP32, static input `[1,3,640,640]`, output `[1,8,8400]`, opset 18, CPUExecutionProvider, letterbox vuông, RGB/255, confidence 0.25, NMS IoU 0.70. Kích thước ONNX khoảng 38 MB. SHA-256: `266fee170b52dd17e03b8a26ba5bcfd41d94a6ca741fe285356468ffb42c8c31`.

ONNX so với checkpoint gốc: 166/166 box tương đương trên 12 ảnh tại confidence 0.25; 1302/1302 tại 0.001. Đánh giá ONNX trên 600 validation với tiền xử lý static: mAP50–95 69.53%, mAP50 85.67%, MAE 3.025 xe/ảnh, F1 macro 75.89%. Không gộp các số này với benchmark training phía trên vì tiền xử lý khác. Laptop thử CPU: khoảng 1.96 ảnh/giây qua HTTP (p50 505 ms, p95 650 ms, 200 ảnh). Không khẳng định 30 FPS realtime.

- [Manifest ONNX và số liệu triển khai](benchmark/results/deployment/)
- [Ảnh minh chứng validation](benchmark/results/evidence/README.md)
- Bộ kiểm thử Việt Nam: 20 clip + 20 ảnh nguồn, 100 khung hình được nhận diện; lưu riêng cho nhóm nghiệm thu học thuật. 600 ảnh validation cũng đã được xuất riêng với tổng số dự đoán/nhãn thật và checksum. Không lấy kết quả định tính này làm độ chính xác ngoài mẫu.

### Chạy demo trên laptop/PC (Python 3.11, CPU)

1. Artifact ONNX đã nghiệm thu và manifest nằm tại [thư mục bàn giao](benchmark/outputs/yolo11s_demo/). Mã nguồn tương ứng và thông tin giấy phép: [YOLO11-S source](training/yolo11s_source/).
2. Sau khi clone/pull, kiểm tra hai tệp `yolo11s_fp32_640.onnx` và `yolo11s_fp32_640.manifest.json` đã có tại `ai/benchmark/outputs/yolo11s_demo/`. Kiểm tra SHA-256 trước khi chạy. Chỉ hai artifact bàn giao này được theo dõi trong Git; các output thử nghiệm khác vẫn bị ignore.
3. Cài môi trường bằng PowerShell (không cần training, Colab, API trả phí):

```powershell
python -m venv ai/.venv
.\ai\.venv\Scripts\python.exe -m pip install -r ai/engine/yolo_demo/requirements-demo.txt
.\ai\.venv\Scripts\python.exe -m ai.engine.yolo_demo.serve --port 8765
```

4. Mở http://127.0.0.1:8765/ trên chính máy chạy service. Chọn ảnh hoặc MP4; bấm phát video. Demo nhận diện mỗi khung hình, không cộng dồn số xe qua nhiều frame. ROI có thể nạp JSON theo camera; chưa hiệu chỉnh thì không suy ra mật độ. Video frame rate và AI throughput là hai đại lượng khác nhau.

### Gọi thử inference API local

```powershell
curl.exe http://127.0.0.1:8765/api/status
curl.exe -X POST http://127.0.0.1:8765/api/detect -H "Content-Type: image/jpeg" -H "X-Frame-Id: 1" --data-binary "@frame.jpg"
```

Đây là API demo đã chạy, trả `frame_id`, `width`, `height`, `detections` (xyxy, class_id, label, score), `counts`, `count`, `detector_ms`, `processing_ms`. Chỉ loopback, cùng origin; không mở ra Internet. Khi bận 429 thì bỏ frame cũ; không biến mất quan sát thành zero.

## 4. Hợp nhất trận pháp | Ghép vào Backend

- Đọc [hợp đồng AI Engine v1](../AI_ENGINE.md) và [đề xuất adapter Backend](engine/BACKEND_ADAPTER_PROPOSAL.md). `POST /v1/analyze` chạy bằng [dịch vụ riêng](engine/analyze/README.md), khác với API demo ở trên.
- Backend nhận frame có camera_id, stream_id, frame_id và observed_at, gọi inference; ánh xạ ROI theo camera/hướng. Dùng điểm giữa cạnh đáy bbox để đếm xe hiện diện; ByteTrack là hướng tích hợp tiếp theo, chưa có trong demo. Không cộng xe qua frame, tránh đếm trùng camera.
- Ánh xạ hướng north/east/south/west → a/b bằng cấu hình thực tế; không hard-code. Backend hiện nhận JSON `{"a": int, "b": int}` ở `/api/ai/count`, có giới hạn MAX_CARS=40 và xác thực nội bộ. Không ép giá trị vượt giới hạn thành 40 hoặc thiếu quan sát thành 0. Không đưa khóa xác thực vào Git.
- Quan sát quá 3s hoặc sai phiên/thứ tự phải bỏ; nếu ROI chưa hiệu chỉnh, báo uncalibrated; không biến thành tín hiệu điều khiển. Nhóm xác nhận mapping, capacity, quy tắc fallback và kiểm thử mô phỏng an toàn trước ghép ESP.

## 5. Tàng kinh các | Tài liệu, nguồn và phạm vi

- [Bộ test và 20 ảnh minh chứng Việt Nam](dataset/test/README.md) · [Benchmark](benchmark/README.md).
- Dataset: [UVH-26-MV, IISc](https://huggingface.co/datasets/iisc-aim/UVH-26), CC BY 4.0, [bài báo](https://arxiv.org/abs/2511.02563). Ảnh minh chứng được bổ sung khung dự đoán và ghi nguồn. Nguồn Việt Nam: [UIT HCMC Traffic](https://mmlab.uit.edu.vn/dataset/2023/09/25/datasets9), [AIC HCMC 2020](https://github.com/hcmcaic/ai-challenge-2020); không tái phân phối media khi quyền chưa rõ.
- Model UVH-26: [model card](https://huggingface.co/iisc-aim/UVH-26); YOLO của Ultralytics có [điều kiện AGPL-3.0](https://www.ultralytics.com/license) cần kiểm tra đối với trọng số/chương trình được phân phối. Không mặc định ONNX là artifact không có nghĩa vụ giấy phép.
- Không commit notebook train, dữ liệu huấn luyện raw, checkpoint, cache, thông tin riêng, code nghiệp vụ Backend/ESP chưa được duyệt. Bộ test mẫu là ngoại lệ được tách riêng. Nhánh `feature/ai-review` chỉ preview; chưa merge nhánh chính.

> Thiên lôi có thể động cửu tiêu, nhưng số liệu không được phép động một chữ. Có kiểm chứng mới có chân truyền.
