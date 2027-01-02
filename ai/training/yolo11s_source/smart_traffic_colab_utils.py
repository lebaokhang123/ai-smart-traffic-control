"""Tiện ích dùng chung cho bộ thực nghiệm Google Colab — Smart Traffic AI.

Đảm bảo cả 3 phương pháp (YOLO11-S, DAMO-YOLO-T, RT-DETRv2-S) được chuẩn bị dữ liệu,
ánh xạ lớp từ checkpoint gốc UVH-26-MV, đánh giá theo tiêu chuẩn COCO, tính MAE đếm xe,
Confusion Matrix, Precision-Recall Curve, Latency/FPS và lưu kết quả theo CÙNG MỘT SCHEMA
để `04_Benchmark_Comparison.ipynb` tổng hợp tự động.

Không chứa bất kỳ số liệu giả lập hay kết quả chọn sẵn mô hình nào.
"""

from __future__ import annotations

import csv
import hashlib
from importlib import invalidate_caches
from importlib.metadata import PackageNotFoundError, version
import json
import math
import os
import platform
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from threading import Event, Lock
from typing import Any, Callable

from PIL import Image, ImageDraw

# ==============================================================================
# Hằng số cấu hình chuẩn của thực nghiệm công bằng
# ==============================================================================
DATASET_REPO = "iisc-aim/UVH-26"
DATASET_REV = "59f82c57821e8a54dc40bc1f42e83909dbad0b70"
MODEL_REPO = "iisc-aim/UVH-26"
MODEL_REV = "4a22412775adb6f97f22735647afee976b4638a0"

SEED = 42
TARGET_IMGSZ = 640
DEFAULT_EPOCHS = 30
EXPECTED_TRAIN_COUNT = 3000
EXPECTED_VAL_COUNT = 600

# Ngưỡng đánh giá thống nhất
COCO_SCORE_THRESHOLD = 0.001   # Ngưỡng điểm thấp để tính AP & PR Curve chuẩn COCO
OP_CONF_THRESHOLD = 0.25       # Ngưỡng vận hành thống nhất cho P/R/F1, MAE, Confusion Matrix
OP_IOU_MATCH = 0.50            # Ngưỡng IoU khớp TP cho P/R/F1 và Confusion Matrix
MERGED_CLASS_NMS_IOU = 0.70    # NMS sau khi gộp nhiều lớp UVH-26 (vd Hatchback/Sedan -> car)

TARGET_CLASSES: dict[int, str] = {
    0: "motorcycle",
    1: "car",
    2: "bus",
    3: "truck",
}
CLASS_NAMES: list[str] = [TARGET_CLASSES[i] for i in range(4)]

CLASS_COLORS: dict[int, tuple[int, int, int]] = {
    0: (255, 140, 0),   # motorcycle
    1: (0, 180, 255),   # car
    2: (40, 200, 80),   # bus
    3: (240, 60, 80),   # truck
}

# Ánh xạ 0-indexed (0..13) của checkpoint gốc YOLO11-S & DAMO-YOLO-T sang 4 lớp mục tiêu (0..3)
# Nguồn: yolov11_s.yml, damo_yolo_t.yml, uvh_classes.txt
# 0:Hatchback, 1:Sedan, 2:SUV, 3:MUV, 4:Bus, 5:Truck, 6:Three-wheeler,
# 7:Two-wheeler, 8:LCV, 9:Mini-bus, 10:tempo-traveller, 11:bicycle, 12:Van, 13:Others
UVH14_ZERO_INDEXED_TO_TARGET4: dict[int, int] = {
    7: 0,   # Two-wheeler -> motorcycle
    0: 1,   # Hatchback -> car
    1: 1,   # Sedan -> car
    2: 1,   # SUV -> car
    3: 1,   # MUV -> car
    12: 1,  # Van / Vans -> car
    4: 2,   # Bus -> bus
    9: 2,   # Mini-bus -> bus
    5: 3,   # Truck -> truck
}

# Ánh xạ 1-indexed (1..14) của checkpoint gốc RT-DETRv2-S (num_classes=15, remap_mscoco_category=False)
# sang 4 lớp mục tiêu (0..3). Các chỉ số 0, 7, 9, 11, 12, 14 nằm ngoài phạm vi 4 lớp v1.
UVH15_ONE_INDEXED_TO_TARGET4: dict[int, int] = {
    k + 1: v for k, v in UVH14_ZERO_INDEXED_TO_TARGET4.items()
}

CHECKPOINT_SPECS: dict[str, dict[str, Any]] = {
    "yolo11s": {
        "display_name": "YOLO11-S",
        "repo_relpath": "weights/YOLOv11-S/UVH-26-MV-YOLOv11-S.pt",
        "config_relpath": "configs/yolov11_s.yml",
        "sha256": "12dbeb8f6fa207d19446fa652fc4313359fbec267027c8c01641004dcf1d0150",
        "pretrain_num_classes": 14,
        "pretrain_indexing": "0-indexed (0..13)",
    },
    "damoyolo_t": {
        "display_name": "DAMO-YOLO-T",
        "repo_relpath": "weights/DAMO-YOLO-T/UVH-26-MV-DAMO-YOLO-T.pth",
        "config_relpath": "configs/damo_yolo_t.yml",
        "sha256": "751776e35dbd1f2ff61241910aaa70b8afee79751b3473275bdfc221ab23f5c6",
        "pretrain_num_classes": 14,
        "pretrain_indexing": "0-indexed (0..13)",
    },
    "rtdetrv2_s": {
        "display_name": "RT-DETRv2-S",
        "repo_relpath": "weights/RT-DETRv2-S/UVH-26-MV-RT-DETRv2-S.pth",
        "config_relpath": "configs/rtdetrv2_s.yaml",
        "sha256": "da733d3e3934d5d0c10766ae06f33d0d8e6845902decf507b9ef22e02c854bb1",
        "pretrain_num_classes": 15,
        "pretrain_indexing": "1-indexed COCO category_id (1..14) inside 15-logit head (note: HF rtdetrv2_s.yaml mistakenly wrote num_classes=16)",
    },
}

USER_AGENT = "SmartTraffic-Colab-Benchmark/1.0"


# ==============================================================================
# 1. Thiết lập môi trường, Seed và Đường dẫn Colab / Local
# ==============================================================================
def require_cuda() -> None:
    """Kiểm tra CUDA và toán tử NMS của bộ torch/torchvision cài sẵn."""
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("Cần GPU CUDA. Trong Colab, chọn Runtime → Change runtime type → T4 GPU.")

    try:
        from torchvision.ops import nms

        boxes = torch.tensor([[0.0, 0.0, 1.0, 1.0]], device="cuda:0")
        scores = torch.ones(1, device="cuda:0")
        nms(boxes, scores, 0.5)
        torch.cuda.synchronize(0)
    except (ImportError, RuntimeError, OSError) as exc:
        raise RuntimeError(
            f"GPU {torch.cuda.get_device_name(0)} không chạy được CUDA NMS với "
            f"torch {torch.__version__} / CUDA {torch.version.cuda}. "
            "Dùng một runtime GPU Colab sạch với cặp torch/torchvision đi kèm."
        ) from exc


def _run_colab_setup(command: list[str], stage: str, env: dict[str, str] | None = None) -> None:
    result = subprocess.run(
        command, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        encoding="utf-8", errors="replace", check=False,
    )
    # Keep resolver diagnostics visible in Colab, including when pip exits early.
    output = re.sub(r"(?i)\b(?:https?|socks5h?|ssh|ftp)://[^\s<>\"']+", "[URL redacted]", result.stdout)
    output = re.sub(r"(?im)\b((?:proxy-)?authorization)\s*[:=][^\r\n]*", r"\1: [redacted]", output)
    output = re.sub(
        r"(?i)\b((?:[\w-]+[_-])?(?:token|password|passwd|secret|api[_-]?key))\s*[:=]\s*"
        r"(?:\"[^\"]*\"|'[^']*'|[^\s,;]+)",
        r"\1=[redacted]", output,
    )
    output = re.sub(r"\b(?:gh[pousr]_|github_pat_|hf_|sk-)[A-Za-z0-9_-]{12,}\b", "[redacted]", output)
    print(f"[Colab {stage}] exit={result.returncode}", flush=True)
    if output.strip():
        print(output.rstrip(), flush=True)
    if result.returncode:
        raise RuntimeError(f"Colab {stage} thất bại (exit {result.returncode}). Xem log ngay phía trên.")


def install_colab_dependencies(
    *requirements: str,
    evaluate_coco: bool = True,
    minimum_versions: dict[str, str] | None = None,
    allow_antlr_source: bool = False,
) -> dict[str, str]:
    """Giữ bộ thư viện sẵn có nếu phù hợp và cài phần còn thiếu bằng pip của kernel."""
    from packaging.version import Version

    fallback_versions = {"matplotlib": "3.10.0", "pandas": "2.2.3", "seaborn": "0.13.2"}
    fallback_versions.update(minimum_versions or {})
    exact = dict(req.split("==", 1) for req in requirements)
    if evaluate_coco:
        exact["pycocotools"] = "2.0.10"

    runtime_packages = (
        "torch", "torchvision", "torchaudio", "numpy", "Pillow", "opencv-python",
        "opencv-python-headless", "opencv-contrib-python", "opencv-contrib-python-headless",
        "scipy", "ultralytics-thop",
    )
    installed = {}
    for name in dict.fromkeys((*runtime_packages, *fallback_versions, *exact)):
        try:
            installed[name] = version(name)
        except PackageNotFoundError:
            continue

    needed = {
        name: floor for name, floor in fallback_versions.items()
        if name not in installed or Version(installed[name]) < Version(floor)
    }
    needed.update({name: pin for name, pin in exact.items() if installed.get(name) != pin})
    constraints = [f"{name}=={pin}" for name, pin in installed.items() if name not in needed]
    pins = [f"{name}=={pin}" for name, pin in needed.items()]
    print(f"[Colab dependency setup] Python {platform.python_version()}", flush=True)
    print("Runtime packages:", ", ".join(f"{name}={installed.get(name, 'missing')}" for name in runtime_packages), flush=True)
    print("Constraints:", ", ".join(constraints) or "(none)", flush=True)
    print("Install:", ", ".join(pins) or "(all required packages already installed)", flush=True)

    if pins:
        # This notebook installs public packages only. Avoid inheriting private index configuration.
        pip_env = {name: value for name, value in os.environ.items() if not name.upper().startswith("PIP_")}
        pip_env["PIP_CONFIG_FILE"] = os.devnull
        with tempfile.TemporaryDirectory(prefix="smart_traffic_pip_") as temp_dir:
            constraint_file = Path(temp_dir) / "constraints.txt"
            constraint_file.write_text("\n".join(constraints) + "\n", encoding="utf-8")
            cmd = [
                sys.executable, "-m", "pip", "install", "--disable-pip-version-check",
                "--progress-bar", "off", "--only-binary=:all:", "--index-url", "https://pypi.org/simple",
            ]
            if allow_antlr_source:
                # OmegaConf 2.3.0 requires the pure-Python antlr4 4.9.3 sdist.
                cmd.append("--no-binary=antlr4-python3-runtime")
            _run_colab_setup([*cmd, "--constraint", str(constraint_file), *pins], "pip", pip_env)
        invalidate_caches()

    modules = {
        "matplotlib": "matplotlib.pyplot", "PyYAML": "yaml", "scikit-image": "skimage",
        "opencv-python": "cv2", "pycocotools": "pycocotools.cocoeval",
    }
    required = (*fallback_versions, *exact)
    imports = [modules.get(name, name.replace("-", "_")) for name in required]
    if "ultralytics" in exact or allow_antlr_source:
        imports.append("cv2")
    probe = "from importlib import import_module\n"
    probe += "".join(f"import_module({name!r})\n" for name in dict.fromkeys(imports))
    if "ultralytics" in exact:
        probe += "from ultralytics import YOLO\n"
    _run_colab_setup([sys.executable, "-c", probe], "import smoke test")

    return {name: version(name) for name in required}


def set_global_seed(seed: int = SEED) -> None:
    """Cố định seed cho Python, NumPy và PyTorch (nếu đã cài)."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def collect_env_info() -> dict[str, Any]:
    """Thu thập thông tin phần cứng, GPU, CUDA, Python và PyTorch."""
    info: dict[str, Any] = {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "cuda_available": False,
        "gpu_name": "CPU",
        "gpu_count": 0,
        "gpu_vram_gb": 0.0,
        "torch_version": None,
        "cuda_version": None,
    }
    try:
        import torch

        info["torch_version"] = torch.__version__
        info["cuda_version"] = torch.version.cuda
        info["cuda_available"] = bool(torch.cuda.is_available())
        if info["cuda_available"]:
            info["gpu_count"] = torch.cuda.device_count()
            info["gpu_name"] = torch.cuda.get_device_name(0)
            props = torch.cuda.get_device_properties(0)
            info["gpu_vram_gb"] = round(props.total_memory / (1024**3), 2)
    except ImportError:
        pass
    return info


def setup_experiment_paths(drive_root: str | Path, local_work_dir: str | Path = "/content/smart_traffic_work") -> dict[str, Path]:
    """Chuẩn bị cây thư mục lưu trữ bền vững trên Google Drive và ổ SSD tạm của Colab."""
    d_root = Path(drive_root).resolve()
    w_root = Path(local_work_dir).resolve()

    paths = {
        "drive_root": d_root,
        "work_root": w_root,
        "project_ai_dir": d_root / "ai",
        "manifests_dir": d_root / "ai" / "dataset" / "manifests",
        "configs_dir": d_root / "ai" / "dataset" / "configs",
        "raw_uvh26_dir": w_root / "dataset" / "raw" / "uvh26",
        "csv_dir": w_root / "dataset" / "processed" / "csv_v1",
        "yolo_dir": w_root / "dataset" / "processed" / "yolo_4cls_v1",
        "coco0_dir": w_root / "dataset" / "processed" / "coco_0idx_4cls_v1",
        "coco1_dir": w_root / "dataset" / "processed" / "coco_1idx_4cls_v1",
        "models_dir": d_root / "ai" / "models" / "uvh26_mv",
        "results_dir": d_root / "benchmark_results",
        "checkpoints_dir": d_root / "finetune_checkpoints",
    }
    for k in ("results_dir", "checkpoints_dir", "models_dir", "raw_uvh26_dir", "csv_dir"):
        paths[k].mkdir(parents=True, exist_ok=True)
    return paths


# ==============================================================================
# 2. Tải Checkpoint, Annotations & Ảnh UVH-26 (Resumable, SHA-256 verified)
# ==============================================================================
def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


_MAX_DOWNLOAD_WORKERS = 4
_DOWNLOAD_START_INTERVAL = 0.3
_DOWNLOAD_LOCK = Lock()
_COOLDOWN_UNTIL = 0.0
_NEXT_DOWNLOAD_START = 0.0


class _DownloadRateLimited(RuntimeError):
    pass


def _wait_download_slot(cancel: Event | None) -> None:
    global _NEXT_DOWNLOAD_START
    while True:
        with _DOWNLOAD_LOCK:
            if cancel is not None and cancel.is_set():
                raise RuntimeError("Dừng batch tải ảnh sau khi Hugging Face tiếp tục trả HTTP 429.")
            now = time.monotonic()
            wait = max(_COOLDOWN_UNTIL, _NEXT_DOWNLOAD_START) - now
            if wait <= 0:
                _NEXT_DOWNLOAD_START = now + _DOWNLOAD_START_INTERVAL
                return
        if cancel is None:
            time.sleep(wait)
        else:
            cancel.wait(wait)


def _pause_after_429(headers: Any, attempt: int) -> None:
    global _COOLDOWN_UNTIL
    headers = headers or {}
    delays = []
    retry_after = headers.get("Retry-After", "").strip()
    if retry_after:
        try:
            if retry_after.isascii() and retry_after.isdigit():
                delays.append(int(retry_after))
            else:
                retry_date = parsedate_to_datetime(retry_after)
                if retry_date.tzinfo is None:
                    retry_date = retry_date.replace(tzinfo=timezone.utc)
                delays.append(retry_date.timestamp() - time.time())
        except (ValueError, TypeError, OverflowError, OSError):
            pass
    delays.extend(int(reset) for reset in re.findall(r";\s*t=(\d+)\b", headers.get("RateLimit", "")))
    # Hub resolver limits use five-minute windows. Honour longer server waits.
    delay = max(2, max(delays)) if delays else 300 * 2 ** min(attempt - 1, 2)
    with _DOWNLOAD_LOCK:
        now = time.monotonic()
        if now + delay > _COOLDOWN_UNTIL:
            if now >= _COOLDOWN_UNTIL or now + delay - _COOLDOWN_UNTIL >= 1:
                print(f"[Download] HTTP 429: tạm dừng tất cả worker ít nhất {math.ceil(delay)} giây.", flush=True)
            _COOLDOWN_UNTIL = now + delay


def download_with_resume(
    url: str, dest: Path, expected_sha256: str | None = None, retries: int = 4, *, cancel: Event | None = None,
) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        if expected_sha256 is None or sha256_file(dest) == expected_sha256:
            return dest

    part = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(1, retries + 1):
        existing = part.stat().st_size if part.exists() else 0
        headers = {"User-Agent": USER_AGENT}
        if existing > 0:
            headers["Range"] = f"bytes={existing}-"
        req = urllib.request.Request(url, headers=headers)
        _wait_download_slot(cancel)
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                status = getattr(resp, "status", 200)
                if status == 206:
                    content_range = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", resp.headers.get("Content-Range", ""))
                    if (not content_range or int(content_range[1]) != existing
                            or int(content_range[2]) + 1 != int(content_range[3])):
                        raise OSError(f"Phản hồi Range không khớp với tệp tải dở {part.name}")
                mode = "ab" if status == 206 and existing > 0 else "wb"
                received = 0
                with part.open(mode) as f:
                    while True:
                        chunk = resp.read(1024 * 512)
                        if not chunk:
                            break
                        f.write(chunk)
                        received += len(chunk)
                length = resp.headers.get("Content-Length")
                if ((length is not None and received != int(length))
                        or (status == 206 and existing + received != int(content_range[3]))):
                    raise OSError(f"Phản hồi tải chưa đủ cho {dest.name}")
            break
        except Exception as exc:
            if isinstance(exc, urllib.error.HTTPError) and exc.code == 429:
                _pause_after_429(exc.headers, attempt)
                exc.close()
                if attempt == retries:
                    if cancel is not None:
                        cancel.set()
                    raise _DownloadRateLimited(
                        f"Hugging Face vẫn trả HTTP 429 sau {attempt} lần thử cho {dest.name}. Giữ các tệp đã tải và .part."
                    ) from None
                continue
            if (isinstance(exc, urllib.error.HTTPError) and exc.code == 416 and existing > 0
                    and (exc.headers or {}).get("Content-Range", "").strip() == f"bytes */{existing}"):
                exc.close()
                break
            if attempt == retries:
                raise RuntimeError(f"Tải thất bại {url}: {exc}") from exc
            time.sleep(min(2**attempt, 8))

    if expected_sha256 is not None:
        got = sha256_file(part)
        if got != expected_sha256:
            part.unlink(missing_ok=True)
            raise RuntimeError(f"Lệch SHA-256 cho {dest.name}: nhận {got}, kỳ vọng {expected_sha256}")
    part.replace(dest)
    return dest


def ensure_checkpoint(model_key: str, models_dir: Path) -> Path:
    """Đảm bảo checkpoint UVH-26-MV của mô hình tồn tại trên Drive và khớp SHA-256."""
    spec = CHECKPOINT_SPECS[model_key]
    rel = spec["repo_relpath"]
    dest = models_dir / rel
    url = f"https://huggingface.co/{MODEL_REPO}/resolve/{MODEL_REV}/{rel}"
    download_with_resume(url, dest, expected_sha256=spec["sha256"])

    cfg_rel = spec["config_relpath"]
    cfg_dest = models_dir / cfg_rel
    cfg_url = f"https://huggingface.co/{MODEL_REPO}/resolve/{MODEL_REV}/{cfg_rel}"
    download_with_resume(cfg_url, cfg_dest)
    return dest


_MV_ANNOTATIONS = ("UVH-26-Train/UVH-26-MV-Train.json", "UVH-26-Val/UVH-26-MV-Val.json")


def _cache_uvh26_on_drive(raw_local: Path, raw_drive: Path, rel_paths: set[str], from_drive: set[str]) -> None:
    """Copy only the complete selection and two annotations to mounted Drive."""
    pending = []
    for rel in sorted(rel_paths):
        path = Path(rel)
        if path.is_absolute() or ".." in path.parts:
            raise OSError(f"Đường dẫn không hợp lệ trong manifest UVH-26: {rel}")
        src, dst = raw_local / rel, raw_drive / rel
        if dst.is_file():
            if rel not in from_drive and sha256_file(src) != sha256_file(dst):
                raise OSError(f"Cache Drive có nội dung khác, giữ nguyên tệp: {dst}")
        else:
            pending.append((src, dst))

    needed = sum(src.stat().st_size for src, _ in pending)
    if not pending:
        print(f"[Drive cache] Đã có đủ {len(rel_paths)} tệp UVH-26.", flush=True)
        return
    raw_drive.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(raw_drive).free
    if free < needed:
        print(f"[Drive cache] Bỏ qua: cần {needed:,} byte, Drive còn {free:,} byte.", flush=True)
        return

    print(f"[Drive cache] Sao chép {len(pending)} tệp ({needed:,} byte) từ SSD.", flush=True)
    for count, (src, dst) in enumerate(pending, 1):
        dst.parent.mkdir(parents=True, exist_ok=True)
        part = dst.with_name(dst.name + ".cache-part")
        try:
            shutil.copyfile(src, part)
            expected = sha256_file(src)
            if sha256_file(part) != expected:
                raise OSError(f"Bản sao Drive lệch SHA-256: {dst}")
            if dst.exists():
                if sha256_file(dst) != expected:
                    raise OSError(f"Cache Drive có nội dung khác, giữ nguyên tệp: {dst}")
            else:
                part.replace(dst)
        finally:
            part.unlink(missing_ok=True)
        if count % 300 == 0 or count == len(pending):
            print(f"[Drive cache] {count}/{len(pending)} tệp.", flush=True)


def ensure_uvh26_subset_and_csv(
    paths: dict[str, Path],
    workers: int = _MAX_DOWNLOAD_WORKERS,
    require_full_3000_600: bool = True,
) -> dict[str, Any]:
    """Đảm bảo đủ 3.000 ảnh train + 600 ảnh val theo đúng selection JSON (seed=42) và sinh CSV chuẩn.

    Nếu Daddy đã giải nén sẵn ảnh trên Drive (`drive_root/ai/dataset/raw/uvh26`), hàm sẽ ưu tiên
    dùng ảnh đó hoặc chỉ tải bù những ảnh còn thiếu về ổ SSD `/content` của Colab để train tốc độ cao.
    """
    manifests_dir = paths["manifests_dir"]
    train_sel_path = manifests_dir / "uvh26_mv_train_selection_n3000_s42.json"
    val_sel_path = manifests_dir / "uvh26_mv_val_selection_n600_s42.json"
    mapping_path = paths["configs_dir"] / "classes_v1.json"

    for req_file in (train_sel_path, val_sel_path, mapping_path):
        if not req_file.exists():
            raise FileNotFoundError(
                f"Không tìm thấy {req_file}. Vui lòng upload gói `ai/dataset/manifests/` và `ai/dataset/configs/` lên Drive theo README.md."
            )

    raw_local = paths["raw_uvh26_dir"]
    raw_drive = paths["project_ai_dir"] / "dataset" / "raw" / "uvh26"
    selected_paths = set()
    from_drive = set()

    # 1. Đảm bảo 2 file annotation MV JSON
    for rel in _MV_ANNOTATIONS:
        local_ann = raw_local / rel
        drive_ann = raw_drive / rel
        if drive_ann.exists() and not local_ann.exists():
            local_ann.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(drive_ann, local_ann)
            from_drive.add(rel)
        elif not local_ann.exists():
            url = f"https://huggingface.co/datasets/{DATASET_REPO}/resolve/{DATASET_REV}/{rel}"
            print(f"[Dataset] Đang tải annotation {rel} ...", flush=True)
            download_with_resume(url, local_ann)

    # 2. Đảm bảo ảnh theo đúng selection JSON
    def _valid_img(p: Path) -> bool:
        if not p.exists() or p.stat().st_size == 0:
            return False
        try:
            with Image.open(p) as im:
                im.verify()
            return True
        except Exception:
            return False

    for split, sel_path in (("train", train_sel_path), ("val", val_sel_path)):
        sel_data = json.loads(sel_path.read_text(encoding="utf-8"))
        images = sel_data["images"]
        missing_items = []
        copied_from_drive = 0

        for img in images:
            rel = img["repo_path"]
            selected_paths.add(rel)
            dst = raw_local / rel
            if _valid_img(dst):
                continue
            drv = raw_drive / rel
            if _valid_img(drv):
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(drv, dst)
                from_drive.add(rel)
                copied_from_drive += 1
            else:
                missing_items.append(img)

        print(
            f"[{split}] Tổng chọn={len(images)} | copy từ Drive={copied_from_drive} | cần tải từ HF={len(missing_items)}",
            flush=True,
        )

        if missing_items:
            t0 = time.time()
            done = 0
            failures = []
            cancel = Event()

            def _dl(item: dict) -> tuple[str, str | None]:
                rel = item["repo_path"]
                url = f"https://huggingface.co/datasets/{DATASET_REPO}/resolve/{DATASET_REV}/{rel}"
                dst = raw_local / rel
                try:
                    download_with_resume(url, dst, cancel=cancel)
                    if not _valid_img(dst):
                        dst.unlink(missing_ok=True)
                        return rel, "corrupt_after_download"
                    return rel, None
                except _DownloadRateLimited:
                    raise
                except Exception as exc:
                    return rel, str(exc)

            with ThreadPoolExecutor(max_workers=min(workers, _MAX_DOWNLOAD_WORKERS)) as pool:
                futs = [pool.submit(_dl, it) for it in missing_items]
                for fut in as_completed(futs):
                    try:
                        rel, err = fut.result()
                    except _DownloadRateLimited:
                        for pending in futs:
                            pending.cancel()
                        raise
                    done += 1
                    if err:
                        failures.append((rel, err))
                    if done % 200 == 0 or done == len(missing_items):
                        print(
                            f"  [{split}] Đã tải {done}/{len(missing_items)} ({time.time()-t0:.1f}s), lỗi={len(failures)}",
                            flush=True,
                        )
            if failures:
                raise RuntimeError(f"Còn {len(failures)} ảnh {split} tải lỗi, ví dụ: {failures[:3]}")

    # 3. Tạo CSV chuẩn từ dữ liệu trên work_root
    summary = build_canonical_csv_from_raw(
        raw_root=raw_local,
        train_sel_path=train_sel_path,
        val_sel_path=val_sel_path,
        mapping_path=mapping_path,
        csv_out_dir=paths["csv_dir"],
    )

    tr_ready = summary["splits"]["train"]["ready_images"]
    va_ready = summary["splits"]["val"]["ready_images"]
    complete = (tr_ready, va_ready) == (EXPECTED_TRAIN_COUNT, EXPECTED_VAL_COUNT)
    if require_full_3000_600 and not complete:
        raise RuntimeError(
            f"Số lượng ảnh chưa khớp điều kiện benchmark công bằng: train={tr_ready} (cần {EXPECTED_TRAIN_COUNT}), val={va_ready} (cần {EXPECTED_VAL_COUNT})."
        )
    drive_mount = Path("/content/drive")
    if (complete and len(selected_paths) == EXPECTED_TRAIN_COUNT + EXPECTED_VAL_COUNT
            and raw_drive.is_relative_to(drive_mount / "MyDrive") and drive_mount.is_mount()):
        try:
            _cache_uvh26_on_drive(raw_local, raw_drive, selected_paths.union(_MV_ANNOTATIONS), from_drive)
        except OSError as exc:
            print(f"[Drive cache] Chưa hoàn tất, giữ ảnh nguồn và các bản sao đã xác minh: {exc}", flush=True)
    return summary


def build_canonical_csv_from_raw(
    raw_root: Path,
    train_sel_path: Path,
    val_sel_path: Path,
    mapping_path: Path,
    csv_out_dir: Path,
) -> dict[str, Any]:
    """Sinh annotations_train.csv, annotations_val.csv, dataset_manifest.csv theo đúng schema chuẩn."""
    cfg = json.loads(mapping_path.read_text(encoding="utf-8"))
    name_to_id = {c["name"]: int(c["id"]) for c in cfg["target_classes"]}
    id_to_name = {int(c["id"]): c["name"] for c in cfg["target_classes"]}
    src_to_target = {k: name_to_id[v] for k, v in cfg["uvh26_name_to_target"].items()}

    ann_cols = [
        "image_id",
        "image_path",
        "image_width",
        "image_height",
        "class_id",
        "class_name",
        "xmin",
        "ymin",
        "xmax",
        "ymax",
        "split",
    ]
    man_cols = [
        "source",
        "split",
        "image_id",
        "file_name",
        "image_path",
        "file_exists",
        "status",
        "image_width",
        "image_height",
        "target_box_count",
        "out_of_scope_count",
    ]

    csv_out_dir.mkdir(parents=True, exist_ok=True)
    all_manifest: list[dict[str, Any]] = []
    split_summaries: dict[str, Any] = {}

    for split, sel_path, split_dir, json_name in (
        ("train", train_sel_path, "UVH-26-Train", "UVH-26-MV-Train.json"),
        ("val", val_sel_path, "UVH-26-Val", "UVH-26-MV-Val.json"),
    ):
        coco = json.loads((raw_root / split_dir / json_name).read_text(encoding="utf-8"))
        sel = json.loads(sel_path.read_text(encoding="utf-8"))
        cat_map = {
            int(c["id"]): src_to_target[c["name"]]
            for c in coco["categories"]
            if c["name"] in src_to_target
        }
        anns_by_img: dict[int, list[dict]] = defaultdict(list)
        for a in coco["annotations"]:
            anns_by_img[int(a["image_id"])].append(a)

        ann_rows: list[dict[str, Any]] = []
        class_counts: Counter[str] = Counter()
        ready_images = 0
        zero_target = 0

        for img in sorted(sel["images"], key=lambda x: int(x["id"])):
            iid = int(img["id"])
            img_path = (raw_root / img["repo_path"]).resolve()
            exists = img_path.exists()
            w = int(img["width"])
            h = int(img["height"])
            seen_boxes = set()
            img_boxes = []
            oos_count = 0

            for a in anns_by_img.get(iid, []):
                cid = int(a["category_id"])
                if cid not in cat_map:
                    oos_count += 1
                    continue
                tid = cat_map[cid]
                x, y, bw, bh = [float(v) for v in a["bbox"]]
                if bw <= 0 or bh <= 0:
                    continue
                xmin = round(max(0.0, min(x, float(w))), 2)
                ymin = round(max(0.0, min(y, float(h))), 2)
                xmax = round(max(0.0, min(x + bw, float(w))), 2)
                ymax = round(max(0.0, min(y + bh, float(h))), 2)
                if xmin >= xmax or ymin >= ymax:
                    continue
                key = (tid, round(xmin), round(ymin), round(xmax), round(ymax))
                if key in seen_boxes:
                    continue
                seen_boxes.add(key)
                img_boxes.append({
                    "image_id": iid,
                    "image_path": img_path.as_posix(),
                    "image_width": w,
                    "image_height": h,
                    "class_id": tid,
                    "class_name": id_to_name[tid],
                    "xmin": xmin,
                    "ymin": ymin,
                    "xmax": xmax,
                    "ymax": ymax,
                    "split": split,
                })

            status = "ready" if exists else "selected_not_downloaded"
            if exists:
                ready_images += 1
                ann_rows.extend(img_boxes)
                for b in img_boxes:
                    class_counts[b["class_name"]] += 1
                if not img_boxes:
                    zero_target += 1

            all_manifest.append({
                "source": "UVH-26-MV",
                "split": split,
                "image_id": iid,
                "file_name": img["file_name"],
                "image_path": img_path.as_posix(),
                "file_exists": exists,
                "status": status,
                "image_width": w,
                "image_height": h,
                "target_box_count": len(img_boxes),
                "out_of_scope_count": oos_count,
            })

        with (csv_out_dir / f"annotations_{split}.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=ann_cols)
            writer.writeheader()
            writer.writerows(ann_rows)

        split_summaries[split] = {
            "selected_images": len(sel["images"]),
            "ready_images": ready_images,
            "zero_target_images": zero_target,
            "boxes": len(ann_rows),
            "class_counts": dict(class_counts),
        }

    with (csv_out_dir / "dataset_manifest.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=man_cols)
        writer.writeheader()
        writer.writerows(all_manifest)

    summary = {"csv_dir": csv_out_dir.as_posix(), "splits": split_summaries}
    (csv_out_dir / "csv_build_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


# ==============================================================================
# 3. Xuất định dạng YOLO & COCO (0-indexed cho RT-DETRv2, 1-indexed cho DAMO-YOLO) từ CSV
# ==============================================================================
def load_csv_split(csv_dir: Path, split: str) -> tuple[list[dict[str, Any]], dict[int, list[dict[str, Any]]]]:
    """Đọc danh sách ảnh ready từ dataset_manifest.csv và các hộp tương ứng từ annotations_{split}.csv."""
    ready_imgs: list[dict[str, Any]] = []
    with (csv_dir / "dataset_manifest.csv").open("r", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["split"] == split and r["status"] == "ready":
                ready_imgs.append(r)
    ready_imgs.sort(key=lambda x: int(x["image_id"]))

    anns_by_img: dict[int, list[dict[str, Any]]] = defaultdict(list)
    with (csv_dir / f"annotations_{split}.csv").open("r", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            anns_by_img[int(r["image_id"])].append(r)
    return ready_imgs, anns_by_img


def export_yolo_from_csv(csv_dir: Path, out_dir: Path, base_root: Path | None = None) -> Path:
    """Chuyển CSV chuẩn sang cấu trúc YOLO (images/{train,val}, labels/{train,val}, data.yaml)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val"):
        img_dir = out_dir / "images" / split
        lbl_dir = out_dir / "labels" / split
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)

        ready_imgs, anns_by_img = load_csv_split(csv_dir, split)
        for row in ready_imgs:
            iid = int(row["image_id"])
            raw_p = Path(row["image_path"])
            src_path = raw_p if raw_p.is_absolute() else ((base_root or Path(".")) / raw_p)
            w = float(row["image_width"])
            h = float(row["image_height"])
            stem = f"uvh26_{split}_{iid}"
            dst_img = img_dir / f"{stem}{src_path.suffix}"
            if not dst_img.exists():
                try:
                    dst_img.hardlink_to(src_path)
                except OSError:
                    shutil.copy2(src_path, dst_img)

            lines = []
            for a in anns_by_img.get(iid, []):
                cid = int(a["class_id"])
                xmin, ymin, xmax, ymax = float(a["xmin"]), float(a["ymin"]), float(a["xmax"]), float(a["ymax"])
                cx = ((xmin + xmax) / 2.0) / w
                cy = ((ymin + ymax) / 2.0) / h
                bw = (xmax - xmin) / w
                bh = (ymax - ymin) / h
                lines.append(f"{cid} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
            (lbl_dir / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

    yaml_path = out_dir / "data.yaml"
    yaml_lines = [
        f"path: {out_dir.as_posix()}",
        "train: images/train",
        "val: images/val",
        "nc: 4",
        "names:",
        "  0: motorcycle",
        "  1: car",
        "  2: bus",
        "  3: truck",
    ]
    yaml_path.write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")
    return yaml_path


def export_coco_from_csv(
    csv_dir: Path,
    out_dir: Path,
    one_indexed_categories: bool = False,
    base_root: Path | None = None,
) -> dict[str, Path]:
    """Chuyển CSV chuẩn sang COCO JSON (hỗ trợ cả 0-indexed cho RT-DETRv2 và 1-indexed cho DAMO-YOLO)."""
    offset = 1 if one_indexed_categories else 0
    ann_dir = out_dir / "annotations"
    ann_dir.mkdir(parents=True, exist_ok=True)
    result_paths: dict[str, Path] = {}

    for split in ("train", "val"):
        img_dir = out_dir / "images" / split
        img_dir.mkdir(parents=True, exist_ok=True)
        ready_imgs, anns_by_img = load_csv_split(csv_dir, split)

        coco_images = []
        coco_anns = []
        ann_id = 1

        for row in ready_imgs:
            iid = int(row["image_id"])
            raw_p = Path(row["image_path"])
            src_path = raw_p if raw_p.is_absolute() else ((base_root or Path(".")) / raw_p)
            fname = f"uvh26_{split}_{iid}{src_path.suffix}"
            dst_img = img_dir / fname
            if not dst_img.exists():
                try:
                    dst_img.hardlink_to(src_path)
                except OSError:
                    shutil.copy2(src_path, dst_img)

            coco_images.append({
                "id": iid,
                "file_name": fname,
                "width": int(row["image_width"]),
                "height": int(row["image_height"]),
            })
            for a in anns_by_img.get(iid, []):
                xmin, ymin, xmax, ymax = float(a["xmin"]), float(a["ymin"]), float(a["xmax"]), float(a["ymax"])
                bw = round(xmax - xmin, 2)
                bh = round(ymax - ymin, 2)
                coco_anns.append({
                    "id": ann_id,
                    "image_id": iid,
                    "category_id": int(a["class_id"]) + offset,
                    "bbox": [round(xmin, 2), round(ymin, 2), bw, bh],
                    "area": round(bw * bh, 2),
                    "iscrowd": 0,
                })
                ann_id += 1

        categories = [
            {"id": cid + offset, "name": cname, "supercategory": "vehicle"}
            for cid, cname in sorted(TARGET_CLASSES.items())
        ]
        json_path = ann_dir / f"instances_{split}.json"
        json_path.write_text(
            json.dumps({"info": {}, "images": coco_images, "annotations": coco_anns, "categories": categories}, indent=2),
            encoding="utf-8",
        )
        result_paths[f"{split}_json"] = json_path
        result_paths[f"{split}_images"] = img_dir
    return result_paths


# ==============================================================================
# 4. Hiển thị mẫu ảnh + Bounding Box kiểm tra trực quan từ CSV
# ==============================================================================
def render_sample_grid_from_csv(
    csv_dir: Path,
    split: str = "val",
    num_samples: int = 4,
    seed: int = SEED,
    base_root: Path | None = None,
) -> list[Image.Image]:
    """Vẽ hộp giới hạn lên một số ảnh mẫu từ CSV để kiểm tra trực quan trong notebook."""
    ready_imgs, anns_by_img = load_csv_split(csv_dir, split)
    with_boxes = [r for r in ready_imgs if int(r["target_box_count"]) > 0]
    rng = random.Random(seed)
    chosen = rng.sample(with_boxes, k=min(num_samples, len(with_boxes)))

    rendered: list[Image.Image] = []
    for row in chosen:
        iid = int(row["image_id"])
        raw_p = Path(row["image_path"])
        src_path = raw_p if raw_p.is_absolute() else ((base_root or Path(".")) / raw_p)
        with Image.open(src_path) as im:
            rgb = im.convert("RGB")
            draw = ImageDraw.Draw(rgb)
            for a in anns_by_img.get(iid, []):
                cid = int(a["class_id"])
                color = CLASS_COLORS.get(cid, (255, 255, 255))
                x1, y1, x2, y2 = float(a["xmin"]), float(a["ymin"]), float(a["xmax"]), float(a["ymax"])
                draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
                draw.text((x1 + 3, max(0.0, y1 - 14)), f"{a['class_name']}", fill=color)
            rendered.append(rgb)
    return rendered


# ==============================================================================
# 5. Tiền xử lý dự đoán & Class-wise NMS (khi gộp 14 lớp -> 4 lớp ở Baseline)
# ==============================================================================
def compute_iou_xyxy(box_a: list[float], box_b: list[float]) -> float:
    ix1 = max(box_a[0], box_b[0])
    iy1 = max(box_a[1], box_b[1])
    ix2 = min(box_a[2], box_b[2])
    iy2 = min(box_a[3], box_b[3])
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    denom = area_a + area_b - inter
    return inter / denom if denom > 0.0 else 0.0


def classwise_nms_single_image(preds: list[dict[str, Any]], iou_threshold: float = MERGED_CLASS_NMS_IOU) -> list[dict[str, Any]]:
    """Lọc trùng hộp cùng lớp (cần thiết khi gộp Hatchback/Sedan/SUV/MUV/Van -> car ở baseline)."""
    by_cls: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for p in preds:
        by_cls[int(p["class_id"])].append(p)

    kept_all: list[dict[str, Any]] = []
    for cid, items in by_cls.items():
        items_sorted = sorted(items, key=lambda x: float(x["score"]), reverse=True)
        kept: list[dict[str, Any]] = []
        for cand in items_sorted:
            cbox = cand["bbox_xyxy"]
            if all(compute_iou_xyxy(cbox, k["bbox_xyxy"]) <= iou_threshold for k in kept):
                kept.append(cand)
        kept_all.extend(kept)
    return kept_all


def remap_and_clean_predictions(
    raw_preds: list[dict[str, Any]],
    class_map: dict[int, int] | None = None,
    apply_merged_nms: bool = False,
    min_score: float = COCO_SCORE_THRESHOLD,
) -> list[dict[str, Any]]:
    """Đưa danh sách dự đoán thô về chuẩn thống nhất:
    `{"image_id": int, "class_id": 0..3, "score": float, "bbox_xyxy": [x1, y1, x2, y2]}`.
    """
    per_img: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for p in raw_preds:
        sc = float(p["score"])
        if sc < min_score:
            continue
        raw_cid = int(p["class_id"])
        if class_map is not None:
            if raw_cid not in class_map:
                continue
            cid = class_map[raw_cid]
        else:
            if raw_cid not in TARGET_CLASSES:
                continue
            cid = raw_cid

        x1, y1, x2, y2 = [float(v) for v in p["bbox_xyxy"]]
        if x2 <= x1 or y2 <= y1:
            continue
        per_img[int(p["image_id"])].append({
            "image_id": int(p["image_id"]),
            "class_id": cid,
            "score": sc,
            "bbox_xyxy": [x1, y1, x2, y2],
        })

    cleaned: list[dict[str, Any]] = []
    for iid in sorted(per_img.keys()):
        items = per_img[iid]
        if apply_merged_nms:
            items = classwise_nms_single_image(items, MERGED_CLASS_NMS_IOU)
        cleaned.extend(items)
    return cleaned


# ==============================================================================
# 6. Bộ đánh giá COCO chung + P/R/F1 + MAE đếm xe + Confusion Matrix + PR Curve
# ==============================================================================
def _evaluate_coco_metrics(
    ready_imgs: list[dict[str, Any]],
    anns_by_img: dict[int, list[dict[str, Any]]],
    predictions: list[dict[str, Any]],
) -> dict[str, Any]:
    """Tính mAP@50:95, mAP@50, AP từng lớp và PR Curve 101 điểm bằng pycocotools."""
    try:
        import numpy as np
        from pycocotools.coco import COCO
        from pycocotools.cocoeval import COCOeval
    except ImportError as exc:
        raise ImportError(
            "Cần cài `pycocotools` và `numpy` để chạy bộ đánh giá COCO chuẩn trên Colab."
        ) from exc

    coco_gt_dict = {
        "info": {},  # COCO.loadRes in pycocotools 2.0.10 expects this key.
        "images": [
            {"id": int(r["image_id"]), "width": int(r["image_width"]), "height": int(r["image_height"]), "file_name": r["file_name"]}
            for r in ready_imgs
        ],
        "categories": [{"id": cid, "name": cname} for cid, cname in sorted(TARGET_CLASSES.items())],
        "annotations": [],
    }
    ann_id = 1
    for iid, rows in anns_by_img.items():
        for r in rows:
            x1, y1, x2, y2 = float(r["xmin"]), float(r["ymin"]), float(r["xmax"]), float(r["ymax"])
            bw, bh = x2 - x1, y2 - y1
            coco_gt_dict["annotations"].append({
                "id": ann_id,
                "image_id": iid,
                "category_id": int(r["class_id"]),
                "bbox": [x1, y1, bw, bh],
                "area": bw * bh,
                "iscrowd": 0,
            })
            ann_id += 1

    coco_gt = COCO()
    coco_gt.dataset = coco_gt_dict
    coco_gt.createIndex()

    coco_dt_list = []
    for p in predictions:
        x1, y1, x2, y2 = p["bbox_xyxy"]
        coco_dt_list.append({
            "image_id": int(p["image_id"]),
            "category_id": int(p["class_id"]),
            "bbox": [x1, y1, x2 - x1, y2 - y1],
            "score": float(p["score"]),
        })

    recall_grid = [round(float(x), 2) for x in np.linspace(0.0, 1.0, 101)]
    if not coco_dt_list:
        zero_pr = {cname: [0.0] * 101 for cname in CLASS_NAMES}
        zero_pr["mean"] = [0.0] * 101
        return {
            "map50_95": 0.0,
            "map50": 0.0,
            "per_class_ap50_95": {cname: 0.0 for cname in CLASS_NAMES},
            "per_class_ap50": {cname: 0.0 for cname in CLASS_NAMES},
            "pr_curve_iou50": {"recall": recall_grid, "precision_by_class": zero_pr},
        }

    coco_dt = coco_gt.loadRes(coco_dt_list)
    coco_eval = COCOeval(coco_gt, coco_dt, iouType="bbox")
    coco_eval.evaluate()
    coco_eval.accumulate()
    coco_eval.summarize()

    # precision array shape: [T(10), R(101), K(4), A(4), M(3)]
    # T=0 -> IoU=0.50; A=0 -> area=all; M=2 -> maxDets=100
    prec = coco_eval.eval["precision"]
    per_class_ap50_95: dict[str, float] = {}
    per_class_ap50: dict[str, float] = {}
    pr_by_class: dict[str, list[float]] = {}

    for k_idx, cid in enumerate(sorted(TARGET_CLASSES.keys())):
        cname = TARGET_CLASSES[cid]
        s_all = prec[:, :, k_idx, 0, 2]
        valid_all = s_all[s_all > -1]
        per_class_ap50_95[cname] = float(np.mean(valid_all)) if valid_all.size > 0 else 0.0

        s_50 = prec[0, :, k_idx, 0, 2]
        valid_50 = s_50[s_50 > -1]
        per_class_ap50[cname] = float(np.mean(valid_50)) if valid_50.size > 0 else 0.0
        pr_by_class[cname] = [round(float(max(0.0, v)), 5) for v in s_50]

    mean_pr = [
        round(float(sum(pr_by_class[cname][r_i] for cname in CLASS_NAMES) / len(CLASS_NAMES)), 5)
        for r_i in range(101)
    ]
    pr_by_class["mean"] = mean_pr

    return {
        "map50_95": float(max(0.0, coco_eval.stats[0])),
        "map50": float(max(0.0, coco_eval.stats[1])),
        "per_class_ap50_95": per_class_ap50_95,
        "per_class_ap50": per_class_ap50,
        "pr_curve_iou50": {
            "recall": recall_grid,
            "precision_by_class": pr_by_class,
        },
    }


def compute_operating_point_metrics(
    ready_imgs: list[dict[str, Any]],
    anns_by_img: dict[int, list[dict[str, Any]]],
    predictions: list[dict[str, Any]],
    conf_threshold: float = OP_CONF_THRESHOLD,
    iou_threshold: float = OP_IOU_MATCH,
) -> dict[str, Any]:
    """Tính Precision, Recall, F1, MAE đếm xe (tổng & từng lớp) và Confusion Matrix 5x5.

    Hoạt động thuần Python (không phụ thuộc GPU) nên có thể smoke test ngay trên local.
    Confusion Matrix kích thước 5x5 với hàng = Ground Truth [0..3, 4=background],
    cột = Predicted [0..3, 4=background/missed].
    """
    preds_by_img: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for p in predictions:
        if float(p["score"]) >= conf_threshold:
            preds_by_img[int(p["image_id"])].append(p)

    n_cls = len(TARGET_CLASSES)
    bg_idx = n_cls  # 4
    cm = [[0 for _ in range(n_cls + 1)] for _ in range(n_cls + 1)]

    tp_by_cls = Counter()
    fp_by_cls = Counter()
    fn_by_cls = Counter()

    abs_err_total_sum = 0.0
    abs_err_cls_sum = Counter()
    num_images = len(ready_imgs)

    for row in ready_imgs:
        iid = int(row["image_id"])
        gt_rows = anns_by_img.get(iid, [])
        dt_rows = sorted(preds_by_img.get(iid, []), key=lambda x: float(x["score"]), reverse=True)

        # 1. Counting MAE trên ảnh (bao gồm cả ảnh 0 xe)
        abs_err_total_sum += abs(len(dt_rows) - len(gt_rows))
        gt_cls_counter = Counter(int(g["class_id"]) for g in gt_rows)
        dt_cls_counter = Counter(int(d["class_id"]) for d in dt_rows)
        for cid in TARGET_CLASSES:
            abs_err_cls_sum[cid] += abs(dt_cls_counter[cid] - gt_cls_counter[cid])

        # 2. Matching cùng lớp trước để tính TP/FP/FN chuẩn object detection
        gt_boxes = [
            {"class_id": int(g["class_id"]), "bbox": [float(g["xmin"]), float(g["ymin"]), float(g["xmax"]), float(g["ymax"])], "matched": False}
            for g in gt_rows
        ]
        dt_matched = [False] * len(dt_rows)

        for d_i, dt in enumerate(dt_rows):
            dcid = int(dt["class_id"])
            best_iou = 0.0
            best_g = -1
            for g_i, gt in enumerate(gt_boxes):
                if gt["matched"] or gt["class_id"] != dcid:
                    continue
                iou = compute_iou_xyxy(dt["bbox_xyxy"], gt["bbox"])
                if iou >= iou_threshold and iou > best_iou:
                    best_iou = iou
                    best_g = g_i
            if best_g >= 0:
                gt_boxes[best_g]["matched"] = True
                dt_matched[d_i] = True
                tp_by_cls[dcid] += 1
                cm[dcid][dcid] += 1

        # 3. Các dự đoán chưa khớp cùng lớp: kiểm tra xem có nhầm sang GT lớp khác không (cho Confusion Matrix)
        for d_i, dt in enumerate(dt_rows):
            if dt_matched[d_i]:
                continue
            dcid = int(dt["class_id"])
            fp_by_cls[dcid] += 1

            best_iou = 0.0
            best_g = -1
            for g_i, gt in enumerate(gt_boxes):
                if gt["matched"]:
                    continue
                iou = compute_iou_xyxy(dt["bbox_xyxy"], gt["bbox"])
                if iou >= iou_threshold and iou > best_iou:
                    best_iou = iou
                    best_g = g_i
            if best_g >= 0:
                gt_cid = gt_boxes[best_g]["class_id"]
                gt_boxes[best_g]["matched"] = True
                fn_by_cls[gt_cid] += 1
                cm[gt_cid][dcid] += 1
            else:
                cm[bg_idx][dcid] += 1  # Background bị dự đoán nhầm thành xe (FP)

        # 4. Các GT hoàn toàn không được phát hiện (FN -> cột background)
        for gt in gt_boxes:
            if not gt["matched"]:
                gcid = gt["class_id"]
                fn_by_cls[gcid] += 1
                cm[gcid][bg_idx] += 1

    total_tp = sum(tp_by_cls.values())
    total_fp = sum(fp_by_cls.values())
    total_fn = sum(fn_by_cls.values())

    micro_p = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    micro_r = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    micro_f1 = (2 * micro_p * micro_r / (micro_p + micro_r)) if (micro_p + micro_r) > 0 else 0.0

    per_cls_prf: dict[str, dict[str, float]] = {}
    for cid, cname in sorted(TARGET_CLASSES.items()):
        tp, fp, fn = tp_by_cls[cid], fp_by_cls[cid], fn_by_cls[cid]
        p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
        per_cls_prf[cname] = {"precision": round(p, 5), "recall": round(r, 5), "f1": round(f1, 5)}

    macro_p = sum(v["precision"] for v in per_cls_prf.values()) / n_cls
    macro_r = sum(v["recall"] for v in per_cls_prf.values()) / n_cls
    macro_f1 = sum(v["f1"] for v in per_cls_prf.values()) / n_cls

    return {
        "conf_threshold": conf_threshold,
        "iou_threshold": iou_threshold,
        "precision": round(macro_p, 5),
        "recall": round(macro_r, 5),
        "f1": round(macro_f1, 5),
        "micro_precision": round(micro_p, 5),
        "micro_recall": round(micro_r, 5),
        "micro_f1": round(micro_f1, 5),
        "per_class_prf": per_cls_prf,
        "mae_total": round(abs_err_total_sum / max(1, num_images), 5),
        "per_class_mae": {
            TARGET_CLASSES[cid]: round(abs_err_cls_sum[cid] / max(1, num_images), 5)
            for cid in sorted(TARGET_CLASSES.keys())
        },
        "confusion_matrix": {
            "labels": CLASS_NAMES + ["background"],
            "matrix": cm,
        },
    }


def evaluate_predictions_common(
    csv_dir: Path,
    predictions: list[dict[str, Any]],
    split: str = "val",
    conf_threshold: float = OP_CONF_THRESHOLD,
) -> dict[str, Any]:
    """Hàm chấm điểm tổng hợp duy nhất cho cả Baseline và Fine-tuned của cả 3 mô hình."""
    ready_imgs, anns_by_img = load_csv_split(csv_dir, split)
    coco_res = _evaluate_coco_metrics(ready_imgs, anns_by_img, predictions)
    op_res = compute_operating_point_metrics(ready_imgs, anns_by_img, predictions, conf_threshold=conf_threshold)
    return {
        "num_eval_images": len(ready_imgs),
        "num_gt_boxes": sum(len(v) for v in anns_by_img.values()),
        **coco_res,
        **op_res,
    }


# ==============================================================================
# 7. Đo Latency (ms) & FPS thống nhất (Warm-up 20 ảnh, đo 200 ảnh, batch=1)
# ==============================================================================
def benchmark_latency(
    infer_one_fn: Callable[[Path], Any],
    image_paths: list[Path],
    warmup: int = 20,
    measure: int = 200,
    use_cuda_sync: bool = True,
) -> dict[str, float]:
    """Đo thời gian suy luận thực tế cho 1 ảnh (batch=1)."""
    if not image_paths:
        raise ValueError("Danh sách ảnh đo latency rỗng.")

    sync_fn = lambda: None
    if use_cuda_sync:
        try:
            import torch

            if torch.cuda.is_available():
                sync_fn = torch.cuda.synchronize
        except ImportError:
            pass

    for i in range(min(warmup, len(image_paths))):
        infer_one_fn(image_paths[i % len(image_paths)])
    sync_fn()

    n_runs = min(measure, len(image_paths))
    times_ms: list[float] = []
    t_start_total = time.perf_counter()
    for i in range(n_runs):
        sync_fn()
        t0 = time.perf_counter()
        infer_one_fn(image_paths[i])
        sync_fn()
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    total_sec = time.perf_counter() - t_start_total

    times_sorted = sorted(times_ms)
    mean_ms = sum(times_sorted) / len(times_sorted)
    p50_ms = times_sorted[int(0.50 * (len(times_sorted) - 1))]
    p95_ms = times_sorted[min(len(times_sorted) - 1, math.ceil(0.95 * len(times_sorted)) - 1)]
    fps = n_runs / total_sec if total_sec > 0 else 0.0

    return {
        "warmup_frames": min(warmup, len(image_paths)),
        "measured_frames": n_runs,
        "latency_mean_ms": round(mean_ms, 3),
        "latency_p50_ms": round(p50_ms, 3),
        "latency_p95_ms": round(p95_ms, 3),
        "fps": round(fps, 3),
    }


# ==============================================================================
# 8. Lưu kết quả chuẩn hóa (JSON + Summary CSV + History CSV) cho Notebook 04
# ==============================================================================
SUMMARY_CSV_COLUMNS = [
    "model_key",
    "model_name",
    "gpu_name",
    "seed",
    "imgsz",
    "epochs",
    "effective_batch_size",
    "train_images",
    "val_images",
    "baseline_map50_95",
    "baseline_map50",
    "finetuned_map50_95",
    "finetuned_map50",
    "delta_map50_95_pp",
    "delta_map50_pp",
    "precision",
    "recall",
    "f1",
    "ap_motorcycle",
    "ap_car",
    "ap_bus",
    "ap_truck",
    "mae_total",
    "mae_motorcycle",
    "mae_car",
    "mae_bus",
    "mae_truck",
    "latency_mean_ms",
    "latency_p50_ms",
    "latency_p95_ms",
    "fps",
    "model_size_mb",
    "training_time_sec",
    "training_time_min",
]


def save_standardized_model_results(
    results_dir: Path,
    model_key: str,
    env_info: dict[str, Any],
    train_config: dict[str, Any],
    baseline_metrics: dict[str, Any],
    finetuned_metrics: dict[str, Any],
    latency_metrics: dict[str, float],
    checkpoint_path: Path,
    training_time_sec: float,
    learning_history: list[dict[str, Any]],
    notes: str = "",
) -> dict[str, Path]:
    """Ghi trọn bộ kết quả của 1 mô hình ra `<model_key>_result.json`, `<model_key>_summary.csv`, `<model_key>_history.csv`."""
    results_dir.mkdir(parents=True, exist_ok=True)
    spec = CHECKPOINT_SPECS[model_key]
    model_size_mb = round(checkpoint_path.stat().st_size / (1024 * 1024), 2) if checkpoint_path.exists() else 0.0

    delta_map50_95_pp = round((finetuned_metrics["map50_95"] - baseline_metrics["map50_95"]) * 100.0, 3)
    delta_map50_pp = round((finetuned_metrics["map50"] - baseline_metrics["map50"]) * 100.0, 3)

    summary_row = {
        "model_key": model_key,
        "model_name": spec["display_name"],
        "gpu_name": env_info.get("gpu_name", "Unknown"),
        "seed": train_config.get("seed", SEED),
        "imgsz": train_config.get("imgsz", TARGET_IMGSZ),
        "epochs": train_config.get("epochs", DEFAULT_EPOCHS),
        "effective_batch_size": train_config.get("effective_batch_size"),
        "train_images": train_config.get("train_images", EXPECTED_TRAIN_COUNT),
        "val_images": finetuned_metrics.get("num_eval_images", EXPECTED_VAL_COUNT),
        "baseline_map50_95": round(baseline_metrics["map50_95"], 5),
        "baseline_map50": round(baseline_metrics["map50"], 5),
        "finetuned_map50_95": round(finetuned_metrics["map50_95"], 5),
        "finetuned_map50": round(finetuned_metrics["map50"], 5),
        "delta_map50_95_pp": delta_map50_95_pp,
        "delta_map50_pp": delta_map50_pp,
        "precision": finetuned_metrics["precision"],
        "recall": finetuned_metrics["recall"],
        "f1": finetuned_metrics["f1"],
        "ap_motorcycle": round(finetuned_metrics["per_class_ap50_95"]["motorcycle"], 5),
        "ap_car": round(finetuned_metrics["per_class_ap50_95"]["car"], 5),
        "ap_bus": round(finetuned_metrics["per_class_ap50_95"]["bus"], 5),
        "ap_truck": round(finetuned_metrics["per_class_ap50_95"]["truck"], 5),
        "mae_total": finetuned_metrics["mae_total"],
        "mae_motorcycle": finetuned_metrics["per_class_mae"]["motorcycle"],
        "mae_car": finetuned_metrics["per_class_mae"]["car"],
        "mae_bus": finetuned_metrics["per_class_mae"]["bus"],
        "mae_truck": finetuned_metrics["per_class_mae"]["truck"],
        "latency_mean_ms": latency_metrics["latency_mean_ms"],
        "latency_p50_ms": latency_metrics["latency_p50_ms"],
        "latency_p95_ms": latency_metrics["latency_p95_ms"],
        "fps": latency_metrics["fps"],
        "model_size_mb": model_size_mb,
        "training_time_sec": round(training_time_sec, 2),
        "training_time_min": round(training_time_sec / 60.0, 2),
    }

    full_payload = {
        "schema_version": "1.0",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model_key": model_key,
        "model_name": spec["display_name"],
        "pretrain_spec": spec,
        "environment": env_info,
        "train_config": train_config,
        "summary": summary_row,
        "baseline": baseline_metrics,
        "finetuned": finetuned_metrics,
        "latency": latency_metrics,
        "checkpoint_path": checkpoint_path.as_posix(),
        "learning_history": learning_history,
        "notes": notes,
    }

    json_path = results_dir / f"{model_key}_result.json"
    csv_path = results_dir / f"{model_key}_summary.csv"
    hist_path = results_dir / f"{model_key}_history.csv"

    json_path.write_text(json.dumps(full_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=SUMMARY_CSV_COLUMNS)
        w.writeheader()
        w.writerow(summary_row)

    hist_cols = ["epoch", "train_loss", "val_map50_95", "val_map50", "lr", "epoch_time_sec"]
    with hist_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=hist_cols)
        w.writeheader()
        for h in learning_history:
            w.writerow({k: h.get(k, "") for k in hist_cols})

    return {"json": json_path, "summary_csv": csv_path, "history_csv": hist_path}
