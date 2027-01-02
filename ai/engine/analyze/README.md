# AI Engine cho Backend | `POST /v1/analyze`

Nhận một ảnh JPEG, chạy YOLO11-S ONNX và trả số xe theo từng hướng, đúng [AI_ENGINE.md](../../../AI_ENGINE.md) v1.0. **Chưa có ByteTrack**: mỗi ảnh được đếm độc lập, nên số xe có thể dao động giữa hai ảnh liên tiếp.

## Chạy

Từ thư mục gốc của repo, Python 3.11:

```powershell
python -m venv ai/.venv
.\ai\.venv\Scripts\python.exe -m pip install -r ai/engine/analyze/requirements.txt
.\ai\.venv\Scripts\python.exe -m ai.engine.analyze.serve
```

Dịch vụ mở tại `http://127.0.0.1:8001` và chỉ nhận yêu cầu từ chính máy đó. Backend có tùy chọn `--ai` thì chạy:

```powershell
python backend/server.py --ai http://127.0.0.1:8001
```

## Vùng đếm xe: `cameras.json`

**File đi kèm chỉ là mẫu**: nửa trái ảnh là `north`, nửa phải là `east`. Phải vẽ lại theo góc đặt camera thật trước khi dùng số xe để điều khiển đèn.

- `polygon`: các đỉnh `[x, y]` của vùng, tính theo tỷ lệ 0–1 so với chiều rộng và chiều cao ảnh, gốc ở góc trên bên trái.
- Xe thuộc vùng chứa **trung điểm cạnh đáy** khung nhận diện. Mỗi xe chỉ được đếm một lần.
- `capacity`: số xe khi vùng gần đầy, lấy từ đếm thủ công. Để `null` nếu chưa đếm; khi đó hướng trả `uncalibrated` và không có mức đông.
- `version`: đổi mỗi khi sửa vùng hoặc dời camera.
- Hướng không khai báo trả `unavailable`.

Phần `{"version", "directions"}` của một camera dùng cùng định dạng với nút "Nạp cấu hình ROI" trong [bản demo](../yolo_demo/README.md), nên có thể xem thử vùng trên ảnh ở đó. Sửa xong thì khởi động lại dịch vụ.

## Demo bằng clip khi không dùng được camera

`cameras.demo-clip.json` có sẵn vùng cho 4 clip Cộng Hòa – Út Tịch trong `ai/dataset/test/vietnam_raw/clips/`. Đường A (`north`) là phía trái dải phân cách, đường B (`east`) là phía phải.

```powershell
.\ai\.venv\Scripts\python.exe -m ai.engine.analyze.serve --cameras ai/engine/analyze/cameras.demo-clip.json
```

Chạy backend với `--ai http://127.0.0.1:8001`, đăng nhập, chọn **Video** rồi mở `uit_conghoa_uttich_1715_s350_e370.mp4`. Clip này có hai đường chênh nhau rõ nhất: với thời gian đặt sẵn 12 giây, khi chạy thử đường A được 8 giây xanh và đường B được 30 giây.

## Khác với đặc tả

- Camera đang bận trả 503 `ENGINE_UNAVAILABLE`, gửi lại bằng ảnh mới.
- Yêu cầu có `Origin` hoặc `Host` lạ trả 403 `FORBIDDEN`, để trang web khác không gọi được AI.

## Kiểm thử

```powershell
.\ai\.venv\Scripts\python.exe -m unittest discover -s ai/engine/tests
```
