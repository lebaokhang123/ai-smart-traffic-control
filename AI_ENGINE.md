# Smart Traffic | Giao tiếp giữa AI Engine và Backend

**Đặc tả đề xuất v1.0 · 29/12/2026 · Dành cho nhóm tích hợp**

Backend có thể dùng ngay JSON bên dưới làm dữ liệu giả lập. API đã có bản chạy được tại [ai/engine/analyze](ai/engine/analyze/README.md), chưa gồm ByteTrack. Cần thống nhất địa chỉ dịch vụ, cách xác thực nội bộ và vùng quan sát trước khi nối camera thật.

## 1. Ai làm gì?

| Thành phần | Nhận | Trả về hoặc thực hiện |
|---|---|---|
| Điện thoại và Web | Quyền camera, mã phiên | Gửi khung hình theo thứ tự về Backend |
| Backend | Ảnh và định danh camera | Xác thực nguồn, gắn thời gian, gọi AI, lưu và hiển thị kết quả |
| AI Engine | Ảnh và cấu hình vùng | Nhận diện, theo dõi, đếm xe hiện diện, ước lượng mức đông theo hướng |
| Backend điều phối | Quan sát còn hiệu lực và trạng thái mạch | Quyết định thời gian, pha đèn, xử lý mất dữ liệu và gửi lệnh |
| ESP8266 | Lệnh từ Backend | Thực thi trên mô hình đèn, báo trạng thái về Backend |

AI chỉ trả quan sát. Không có lệnh GPIO, pha đèn hay số giây đèn xanh trong phản hồi. MQTT giữa Backend và mạch do hai bên đó thống nhất riêng.

## 2. Gọi thử từ Backend

Đề xuất đặt AI trong mạng nội bộ của máy chạy web. Mỗi ảnh gọi đồng bộ `POST /v1/analyze` dưới dạng `multipart/form-data`. Ví dụ dùng đồng hồ hiện tại của máy Backend và một phiên mới để thử một ảnh.

```bash
curl -sS http://127.0.0.1:8001/v1/analyze \
  -F intersection_id=INT_01 -F camera_id=CAM_01 \
  -F stream_id=demo_01 -F frame_id=1 \
  -F "observed_at=$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
  -F 'image=@frame.jpg;type=image/jpeg'
```

| Trường bắt buộc | Quy ước v1 |
|---|---|
| `intersection_id`, `camera_id` | Chuỗi định danh ngã tư và camera đã đăng ký. AI tra cấu hình bằng cặp này |
| `stream_id` | Chuỗi duy nhất cho mỗi lần mở luồng. Đổi khi kết nối lại hoặc reset tracker |
| `frame_id` | Số nguyên dương tăng dần trong phiên, cho phép nhảy số khi bỏ frame |
| `observed_at` | Chuỗi UTC RFC 3339 kết thúc bằng Z, do Backend ghi lúc nhận ảnh từ Web. Chưa đo thời gian ảnh đi từ điện thoại đến Web |
| `image` | Một JPEG tối đa 2 MiB, tối đa 1920 × 1080, đã xoay đúng chiều, cùng tỷ lệ và góc nhìn với cấu hình |

Gửi thử 2 ảnh/giây/camera. Đây là tần suất khởi điểm, cần đo lại. Mỗi camera chỉ có một yêu cầu đang xử lý. Khi bận, giữ ảnh mới nhất và bỏ ảnh cũ. Nếu chạy nhiều tiến trình, định tuyến cùng phiên về cùng nơi giữ tracker.

## 3. Phản hồi thành công · HTTP 200

Ví dụ giả lập cho camera chỉ nhìn thấy hai hướng. Các mốc thời gian cố định dùng cho kiểm thử với đồng hồ giả lập.

```json
{
  "schema_version": "1.0",
  "intersection_id": "INT_01",
  "camera_id": "CAM_01",
  "stream_id": "demo_01",
  "frame_id": 1,
  "observed_at": "2026-12-29T08:00:00Z",
  "model_version": "mock-v1",
  "roi_version": "demo-r1",
  "processing_ms": 120,
  "directions": {
    "north": {"status":"ok","count":8,"capacity":10,"density_ratio":0.8,"density":"high"},
    "east": {"status":"ok","count":0,"capacity":8,"density_ratio":0.0,"density":"low"},
    "south": {"status":"unavailable","count":null,"capacity":null,"density_ratio":null,"density":null},
    "west": {"status":"unavailable","count":null,"capacity":null,"density_ratio":null,"density":null}
  }
}
```

- Năm trường nhận diện và thời gian từ yêu cầu được trả nguyên giá trị. `frame_id` trong JSON là số. `schema_version`, `model_version` và `roi_version` là chuỗi. `processing_ms` là số không âm, đo từ lúc AI nhận yêu cầu đến khi chuẩn bị xong kết quả, chưa gồm thời gian truyền mạng.
- `directions` luôn có bốn khóa như mẫu. Hướng chỉ **nhánh xe đi vào giao lộ từ phía đó**, theo sơ đồ nhóm gán khi đặt camera. Hướng trên màn hình có thể khác hướng Bắc.
- `ok` có số xe nguyên không âm và sức chứa tham chiếu nguyên dương. `uncalibrated` có số xe hợp lệ nhưng ba trường capacity, density_ratio và density đều null. `unavailable` có bốn giá trị null như mẫu khi ngoài góc nhìn hoặc vùng không dùng được.
- `count` là số xe **hiện có** tại một thời điểm. Tám xe đứng yên qua mười ảnh vẫn là tám xe ở mỗi ảnh. Không cộng các ảnh liên tiếp. Lưu lượng qua vạch, số xe dừng hẳn và thời gian chờ chưa thuộc v1.

## 4. Thuật toán và hiệu chỉnh

1. Dùng mô hình ONNX phát hiện phương tiện. ByteTrack gán ID theo phiên. Chỉ đếm ID có quan sát khớp trong ảnh hiện tại, mỗi ID tối đa một lần.
2. Dùng trung điểm cạnh đáy hộp xe để gán vào đa giác ROI trên ảnh gốc. Các ROI bao phủ phần đường vào và tránh chồng nhau. Nếu nằm đúng biên chung, ưu tiên north → east → south → west.
3. Với từng vùng, nhóm đếm thủ công xe khi vùng gần đầy qua nhiều cảnh. Lấy trung vị các số đếm này, làm tròn đến số nguyên dương gần nhất làm `capacity`. Ghi phiên bản mới nếu di chuyển camera hoặc thay ROI. Khi chưa có mẫu đủ tin cậy, dùng `uncalibrated`.
4. Tính `density_ratio = min(count / capacity, 1)`. Đây là chỉ số mức đông tương đối, không có đơn vị xe/km. Giữ nguyên count kể cả khi vượt capacity. Mỗi xe có trọng số 1 nên thay đổi tỷ lệ xe máy và xe lớn có thể ảnh hưởng kết quả.
5. Ngưỡng thử nghiệm dùng tỷ số chưa làm tròn. Dưới 0,30 là `low`, từ 0,30 đến dưới 0,70 là `medium`, từ 0,70 trở lên là `high`. AI trả cả số và nhãn. Backend dùng nhãn đã trả. Hiệu chỉnh trên video validation trước demo và cập nhật phiên bản cấu hình.

## 5. Dữ liệu trễ, lỗi và kiểm thử

Backend chỉ nhận kết quả đúng camera, phiên hiện hành và frame mới hơn kết quả gần nhất. Tạm coi quan sát quá 3 giây so với observed_at là hết hạn ngay cả khi không nhận được bản tin mới. Đánh dấu mất dữ liệu và gọi phương án dự phòng của Backend. Không thay dữ liệu thiếu bằng số 0. Mỗi hướng chỉ có một camera chính để tránh cộng trùng.

```json
{"error":{"code":"UNKNOWN_CAMERA","message":"Chưa có cấu hình camera","retryable":false}}
```

| HTTP | Mã lỗi | Xử lý |
|---|---|---|
| 400 / 413 / 415 | INVALID_INPUT / IMAGE_TOO_LARGE / INVALID_IMAGE | Sửa trường, kích thước hoặc JPEG |
| 404 | UNKNOWN_CAMERA | Kiểm tra mã và cấu hình |
| 409 | OUT_OF_ORDER | Bỏ frame trùng hoặc cũ, không cập nhật tracker lần nữa |
| 503 | ENGINE_UNAVAILABLE | retryable=true, thử ảnh mới sau khi dịch vụ phục hồi |

Các lỗi khác trong bảng có retryable=false. Timeout hoặc lỗi mạng xử lý như mất quan sát. Không ghi ảnh vào log. Khi đổi nghĩa trường hoặc xóa trường, tăng phiên bản chính và phối hợp với Backend trước khi chuyển.

**Bộ thử chung** với capacity 10, số xe 0 / 3 / 7 / 12 phải cho low / medium / high / high và tỷ số 0 / 0,3 / 0,7 / 1. Thử thêm thiếu calibration, mất ảnh, gửi lại frame 1, mở phiên mới và hai camera cùng có frame 1. Kết quả từng phiên phải độc lập.
