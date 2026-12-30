# ⚡ Thí luyện thực địa | Bộ test AI

## Dùng thử
1. Khởi động YOLO11-S ONNX theo [hướng dẫn demo](../../engine/yolo_demo/README.md).
2. Mở http://127.0.0.1:8765/ và chọn các ảnh **gốc** trong `uvh26_sample/` để nhận diện. Không dùng ảnh đã vẽ khung để đo lại model.
3. Xem `vietnam_20/` để đối chiếu trực quan kết quả đã xuất từ cùng ONNX. Đây là minh họa 20 khung hình tại 6 camera, không có nhãn đối chứng thủ công; không suy ra mAP/F1 hay độ chính xác Việt Nam.

## Nội dung
- `uvh26_sample/`: 5 ảnh validation gốc, có ID, số xe nhãn và checksum trong manifest. Không phải tập test độc lập.
- `vietnam_20/`: đúng 20 ảnh JPEG đã nhận diện YOLO11-S, chọn đa dạng số lượng xe và cảnh. Manifest ghi nguồn, mốc thời gian theo video gốc, số dự đoán, hash, ngưỡng confidence 0.25, NMS IoU 0.70. Không cung cấp video gốc hoặc bộ dữ liệu train.
- Bộ thử mở rộng tại máy người phụ trách AI: 16 video 20 giây + 16 ảnh gốc Việt Nam (6 camera), 100 ảnh nhận diện và 600 ảnh validation nhận diện. Nội dung gốc Việt Nam giữ riêng; lấy từ nguồn chính thức nếu cần test thêm.

## Nguồn
- [UVH-26, AIM @ IISc](https://huggingface.co/datasets/iisc-aim/UVH-26), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), [bài báo](https://arxiv.org/abs/2511.02563). Ảnh gốc giữ nguyên byte, chỉ đổi tên theo ID.
- [HCMC AI Challenge 2020, sample_data/videos](https://github.com/hcmcaic/ai-challenge-2020/tree/master/sample_data/videos).
- [Ho Chi Minh Traffic Dataset, Multimedia Lab – UIT (2023)](https://mmlab.uit.edu.vn/dataset/2023/09/25/datasets9). Các khung hình Việt Nam được thêm hộp và nhãn dự đoán để minh họa học thuật; quyền với hình ảnh gốc thuộc nguồn tương ứng. Trang nguồn không nêu rõ giấy phép tái phân phối, không cấp phép lại dữ liệu gốc; kiểm tra quyền sử dụng nếu tái sử dụng.
