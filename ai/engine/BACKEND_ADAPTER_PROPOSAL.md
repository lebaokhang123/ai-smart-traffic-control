# Đề xuất Adapter tương thích AI Engine v1.0 ↔ Backend

**Trạng thái:** Đề xuất kỹ thuật (chưa chỉnh sửa Backend hay ESP8266)  
**Áp dụng cho:** Nhánh AI `feature/ai-review` (`AI_ENGINE.md` v1.0) và nhánh Backend `feature/backend-dashboard-manual-control` (`backend/server.py`).

## 1. Khác biệt hợp đồng hiện tại

| Hạng mục | AI Engine (`AI_ENGINE.md` v1.0) | Backend hiện tại (`backend/server.py`) |
|---|---|---|
| Endpoint | `POST /v1/analyze` | `POST /api/ai/count` |
| Xác thực | Chưa quy định (đề xuất nội bộ) | Header `X-AI-Key` (cấu hình `ai_key` trong `backend/data/config.json`) |
| Request | `multipart/form-data` (ảnh + metadata phiên) | JSON `{"a": int, "b": int}` |
| Hướng | 4 hướng cố định: `north`, `east`, `south`, `west` | 2 đường: `a`, `b` |
| Giá trị đếm | `int >= 0` hoặc `null` (`unavailable`) | Bắt buộc `int` trong `[0, MAX_CARS]` (`MAX_CARS = 40`) |
| Trạng thái/lỗi | `status`: `ok` / `uncalibrated` / `unavailable`, `observed_at` | Không có trường `status`, `observed_at`, hay giá trị thiếu quan sát |

## 2. Nguyên tắc thiết kế Adapter đề xuất

1. **Giữ nguyên schema `AI_ENGINE.md` v1.0** — AI Engine luôn trả 4 hướng (`north`, `east`, `south`, `west`) với đầy đủ `status`, `count`, `capacity`, `density_ratio`, `density`, `observed_at`.
2. **Ánh xạ `a`/`b` qua file cấu hình**, không hard-code giả định `north -> a`, `east -> b`. Ví dụ:
   ```json
   {
     "intersection_id": "INT_01",
     "max_cars": 40,
     "max_staleness_seconds": 3.0,
     "mapping": {"a": "north", "b": "east"}
   }
   ```
3. **Không biến dữ liệu thiếu/lỗi/hết hạn thành `0`**:
   - Nếu `observed_at` quá `3.0` giây so với đồng hồ hiện tại → trả `skip_stale` (không gửi `/api/ai/count`).
   - Nếu hướng `a` hoặc `b` có `status == "unavailable"` hoặc `count is None` → trả `skip_missing_observation` (không ép thành `0`).
   - Nếu `status == "uncalibrated"` nhưng `count` là số nguyên hợp lệ → **cần Backend xác nhận** có cho phép gửi `count` chưa hiệu chỉnh sang `/api/ai/count` hay không (mặc định adapter đề xuất giữ flag `allow_uncalibrated: false` hoặc cấu hình rõ).
4. **Không âm thầm cắt `count > 40` thành `40`**:
   - Nếu `count > max_cars` (40), adapter **từ chối forwarding** và phát tín hiệu `COUNT_OVER_BACKEND_LIMIT` kèm giá trị gốc để Backend/vận hành xử lý (hoặc nâng `MAX_CARS` ở Backend).

## 3. Minh họa chuyển đổi bằng mock

Xem mã minh họa và unit test (chỉ dùng mock, không gọi mạng hay ESP8266):
- [ai/engine/scripts/mock_backend_adapter.py](scripts/mock_backend_adapter.py)
- [ai/engine/tests/test_backend_adapter.py](tests/test_backend_adapter.py)

Chạy kiểm thử:
```powershell
.\ai\.venv\Scripts\python.exe -m unittest discover -s ai/engine/tests -p "test_*.py" -v
```

## 4. Điểm cần nhóm Backend xác nhận ở D01

1. **Cách xử lý mất quan sát:** Backend muốn adapter **ngừng gửi** khi `unavailable`/quá hạn 3 giây (để Backend tự kích hoạt fallback), hay bổ sung một endpoint/trường báo lỗi mới (ví dụ `{"status": "unavailable"}`)?
2. **Giới hạn `MAX_CARS = 40`:** Có thể nâng giới hạn này hoặc chấp nhận mã lỗi `400` / cảnh báo khi đường đông trên 40 xe (đặc biệt khi tính cả xe máy)?
3. **Ánh xạ hướng:** Đường `a` và `b` trên sa bàn/ngã tư demo tương ứng chính xác với hướng nào trong `{north, east, south, west}`?
4. **Trạng thái `uncalibrated`:** Khi chưa hiệu chỉnh `capacity`, Backend có muốn nhận `count` thô không?
5. **Tần suất & xác thực:** Xác nhận tần suất gửi (Backend README ghi ~1 lần/giây, `AI_ENGINE.md` đề xuất thử 2 ảnh/giây) và cách truyền `X-AI-Key` qua biến môi trường (không commit vào Git).
6. **Chuyển phiên bản:** Có kế hoạch nâng `/api/ai/count` lên nhận thẳng schema v1.0 (`observed_at`, `stream_id`, `frame_id`, `density`) hay giữ adapter trung gian?
