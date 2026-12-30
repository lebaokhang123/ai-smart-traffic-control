# ⚡ Thí luyện thực địa | Bộ test Việt Nam

## Chạy thử
1. Khởi động YOLO11-S ONNX theo [hướng dẫn demo](../../engine/yolo_demo/README.md), mở http://127.0.0.1:8765/.
2. Chọn ảnh JPEG trong [vietnam_raw/images](vietnam_raw/images/) hoặc video MP4 trong [vietnam_raw/clips](vietnam_raw/clips/) để tự kiểm thử. Tất cả chưa vẽ khung nhận diện; clip H.264 dài khoảng 20 giây, không âm thanh, có thể phát trên trình duyệt.
3. Xem [vietnam_20](vietnam_20/) để tham khảo 20 ảnh đã nhận diện của YOLO11-S. Không đưa ảnh có khung vào model để đo lại.

## Cấu trúc
```text
test/
├── vietnam_raw/
│   ├── images/        # 20 ảnh gốc chưa vẽ khung
│   ├── clips/         # 20 clip ngắn chưa vẽ khung
│   ├── manifest.csv   # Nguồn, timestamp, SHA-256, kích thước
│   └── manifest.json
└── vietnam_20/
    ├── *.jpg          # 20 ảnh minh chứng YOLO11-S
    └── manifest.json  # Số đếm dự đoán, model SHA, confidence/NMS
```

20 clip/20 ảnh là các đoạn và khung hình chọn từ **6 camera gốc**, không phải 20 camera độc lập. Không có nhãn kiểm đếm thủ công ở bộ Việt Nam; chỉ đánh giá định tính, không suy ra mAP/F1. Bộ 600 validation UVH-26 dùng benchmark được giữ ở [bằng chứng benchmark](../../benchmark/results/evidence/README.md), không lẫn vào dataset demo.

## Nguồn dữ liệu
- [HCMC AI Challenge 2020, sample_data/videos](https://github.com/hcmcaic/ai-challenge-2020/tree/master/sample_data/videos): 2 camera mẫu.
- [Ho Chi Minh Traffic Dataset, Multimedia Lab – UIT (2023)](https://mmlab.uit.edu.vn/dataset/2023/09/25/datasets9): 4 camera tại Nam Kỳ Khởi Nghĩa–Võ Thị Sáu, Dương Bá Trạc–Tạ Quang Bửu, Cộng Hòa–Út Tịch, Cộng Hòa–Trường Chinh.

Chỉ lưu trích đoạn nhỏ phục vụ demo học thuật, không đăng toàn bộ video nguồn, không cấp phép lại ảnh/video; quyền nội dung gốc thuộc bên cung cấp. Trang nguồn không ghi rõ giấy phép tái phân phối, vui lòng kiểm tra quyền sử dụng trước khi sử dụng lại. Manifest ghi liên kết chính thức, mốc thời gian và checksum.
