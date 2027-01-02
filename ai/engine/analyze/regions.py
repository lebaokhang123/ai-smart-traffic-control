"""Vùng quan sát (ROI) của từng camera và cách đếm xe theo hướng, theo AI_ENGINE.md v1.0."""
import json
import math

DIRECTIONS = ("north", "east", "south", "west")  # cũng là thứ tự ưu tiên khi xe nằm đúng biên chung
UNAVAILABLE = {"status": "unavailable", "count": None, "capacity": None, "density_ratio": None, "density": None}


def load_cameras(path):
    """Đọc cameras.json, trả {(intersection_id, camera_id): {"version", "directions"}}."""
    try:
        entries = json.loads(path.read_text(encoding="utf-8"))["cameras"]
        cameras = {}
        for entry in entries:
            key = entry["intersection_id"], entry["camera_id"]
            if not all(isinstance(text, str) and text for text in (*key, entry["version"])):
                raise ValueError(f"{key}: mã và version phải là chuỗi khác rỗng")
            if key in cameras:
                raise ValueError(f"{key}: camera bị khai báo hai lần")
            if not entry["directions"]:
                raise ValueError(f"{key}: cần ít nhất một hướng")
            for name, region in entry["directions"].items():
                _check_region(f"{key} {name}", name, region)
            cameras[key] = {"version": entry["version"], "directions": entry["directions"]}
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError(f"{path}: thiếu trường hoặc sai kiểu ({exc})") from exc
    if not cameras:
        raise ValueError(f"{path}: chưa có camera nào")
    return cameras


def _check_region(where, name, region):
    if name not in DIRECTIONS:
        raise ValueError(f"{where}: hướng phải là một trong {DIRECTIONS}")
    polygon, capacity = region["polygon"], region.get("capacity")
    if len(polygon) < 3 or any(
            len(point) != 2 or not all(type(v) in (int, float) and math.isfinite(v) and 0 <= v <= 1 for v in point)
            for point in polygon):
        raise ValueError(f"{where}: polygon cần ít nhất 3 điểm [x, y] trong khoảng 0–1")
    if capacity is not None and (type(capacity) is not int or capacity <= 0):
        raise ValueError(f"{where}: capacity phải là số nguyên dương hoặc null")


def inside(x, y, polygon):
    """Điểm nằm trong đa giác, tính cả biên (giống viewer.js của bản demo)."""
    hit = False
    a, b = polygon[-1]
    for c, d in polygon:
        edge = (x - a) * (d - b) - (y - b) * (c - a)
        if abs(edge) < 1e-9 and min(a, c) <= x <= max(a, c) and min(b, d) <= y <= max(b, d):
            return True
        if (b > y) != (d > y) and x < (c - a) * (y - b) / (d - b) + a:
            hit = not hit
        a, b = c, d
    return hit


def density(ratio):
    return "low" if ratio < .30 else "medium" if ratio < .70 else "high"


def count_directions(boxes, width, height, regions):
    """Gán mỗi xe vào tối đa một hướng theo trung điểm cạnh đáy của khung."""
    counts = dict.fromkeys(regions, 0)
    for x1, _, x2, y2 in boxes:
        x, y = (x1 + x2) / (2 * width), y2 / height
        for name in DIRECTIONS:
            if name in regions and inside(x, y, regions[name]["polygon"]):
                counts[name] += 1
                break
    result = {}
    for name in DIRECTIONS:
        if name not in regions:
            result[name] = dict(UNAVAILABLE)
            continue
        count, capacity = counts[name], regions[name].get("capacity")
        ratio = None if capacity is None else min(count / capacity, 1)
        result[name] = {"status": "uncalibrated" if capacity is None else "ok", "count": count, "capacity": capacity,
                        "density_ratio": ratio, "density": None if ratio is None else density(ratio)}
    return result
