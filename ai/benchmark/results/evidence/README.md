# Minh chứng nhận diện | UVH-26-MV

24 ảnh validation lựa chọn theo vị trí phân bố đều cùng các trường hợp cực trị, không lọc theo thành công. Mỗi ảnh có overlay YOLO11-S FP32 ONNX, confidence 0.25; GT là số phương tiện theo nhãn bốn lớp.

Nguồn: AIM @ IISc, UVH-26 (The Urban Vision Hackathon Dataset and Models), [dataset card](https://huggingface.co/datasets/iisc-aim/UVH-26), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), [bài báo](https://arxiv.org/abs/2511.02563). Ảnh được bổ sung bounding box, nhãn dự đoán, confidence và số đếm; không phải ảnh gốc nguyên vẹn.

[Manifest từng ảnh](uvh26_manifest.json). 600 ảnh đầy đủ giữ trong gói bàn giao riêng; không đưa nguyên bộ lên repo. Video/ảnh Việt Nam không công bố do chưa xác minh quyền tái phân phối.

| Ảnh | Dự đoán | GT |
|---|---:|---:|
| [UVH 74](uvh26/uvh26_val_74_pred.jpg) | 11 | 1 |
| [UVH 1072](uvh26/uvh26_val_1072_pred.jpg) | 25 | 20 |
| [UVH 2460](uvh26/uvh26_val_2460_pred.jpg) | 7 | 5 |
| [UVH 3775](uvh26/uvh26_val_3775_pred.jpg) | 13 | 13 |
| [UVH 5084](uvh26/uvh26_val_5084_pred.jpg) | 8 | 6 |
| [UVH 6651](uvh26/uvh26_val_6651_pred.jpg) | 13 | 11 |
| [UVH 7632](uvh26/uvh26_val_7632_pred.jpg) | 16 | 14 |
| [UVH 9247](uvh26/uvh26_val_9247_pred.jpg) | 23 | 17 |
| [UVH 10340](uvh26/uvh26_val_10340_pred.jpg) | 24 | 21 |
| [UVH 11546](uvh26/uvh26_val_11546_pred.jpg) | 2 | 3 |
| [UVH 13001](uvh26/uvh26_val_13001_pred.jpg) | 12 | 8 |
| [UVH 15128](uvh26/uvh26_val_15128_pred.jpg) | 11 | 11 |
| [UVH 16351](uvh26/uvh26_val_16351_pred.jpg) | 5 | 4 |
| [UVH 17778](uvh26/uvh26_val_17778_pred.jpg) | 10 | 10 |
| [UVH 19426](uvh26/uvh26_val_19426_pred.jpg) | 19 | 13 |
| [UVH 20786](uvh26/uvh26_val_20786_pred.jpg) | 14 | 11 |
| [UVH 21930](uvh26/uvh26_val_21930_pred.jpg) | 27 | 22 |
| [UVH 23111](uvh26/uvh26_val_23111_pred.jpg) | 19 | 18 |
| [UVH 24777](uvh26/uvh26_val_24777_pred.jpg) | 15 | 10 |
| [UVH 26549](uvh26/uvh26_val_26549_pred.jpg) | 1 | 0 |
| [UVH 9208](uvh26/uvh26_val_9208_pred.jpg) | 0 | 0 |
| [UVH 9730](uvh26/uvh26_val_9730_pred.jpg) | 43 | 29 |
| [UVH 21419](uvh26/uvh26_val_21419_pred.jpg) | 26 | 9 |
| [UVH 117](uvh26/uvh26_val_117_pred.jpg) | 4 | 4 |
