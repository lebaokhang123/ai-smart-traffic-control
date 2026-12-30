"""Download UVH-26 MV annotations, configs, and checkpoints (resumable, SHA-256 verified).

Only downloads Majority Voting (MV) annotations and benchmark candidate weights
(YOLO11-S, DAMO-YOLO-T, RT-DETRv2-S). Never downloads ST annotations or X/L variants.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

DATASET_REPO = "iisc-aim/UVH-26"
DATASET_REV = "59f82c57821e8a54dc40bc1f42e83909dbad0b70"
MODEL_REPO = "iisc-aim/UVH-26"
MODEL_REV = "4a22412775adb6f97f22735647afee976b4638a0"

DATASET_METADATA_FILES = [
    "README.md",
    "dataset_infos.json",
    "UVH-26-Train/UVH-26-MV-Train.json",
    "UVH-26-Val/UVH-26-MV-Val.json",
]

MODEL_FILES = [
    "README.md",
    "uvh_classes.txt",
    "configs/yolov11_s.yml",
    "configs/damo_yolo_t.yml",
    "configs/rtdetrv2_s.yaml",
    "usage/inference_yolov11.py",
    "usage/inference_damo_yolo.py",
    "usage/inference_rtdetrv2.py",
    "weights/YOLOv11-S/UVH-26-MV-YOLOv11-S.pt",
    "weights/DAMO-YOLO-T/UVH-26-MV-DAMO-YOLO-T.pth",
    "weights/RT-DETRv2-S/UVH-26-MV-RT-DETRv2-S.pth",
]

USER_AGENT = "SmartTraffic-D01-D02/1.0"


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def download_file(url: str, dest: Path, expected_sha256: str | None = None, expected_size: int | None = None, retries: int = 4) -> dict:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        size = dest.stat().st_size
        if expected_size is None or size == expected_size:
            digest = sha256_file(dest)
            if expected_sha256 is None or digest == expected_sha256:
                return {"path": str(dest), "size": size, "sha256": digest, "status": "skipped_valid"}

    part = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(1, retries + 1):
        existing = part.stat().st_size if part.exists() else 0
        headers = {"User-Agent": USER_AGENT}
        if existing > 0:
            headers["Range"] = f"bytes={existing}-"
        req = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                status = getattr(resp, "status", 200)
                mode = "ab" if status == 206 and existing > 0 else "wb"
                if mode == "wb":
                    existing = 0
                with part.open(mode) as f:
                    while True:
                        chunk = resp.read(1024 * 512)
                        if not chunk:
                            break
                        f.write(chunk)
            break
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            if attempt == retries:
                raise RuntimeError(f"Failed downloading {url} after {retries} attempts: {exc}") from exc
            time.sleep(min(2**attempt, 10))

    size = part.stat().st_size
    if expected_size is not None and size != expected_size:
        raise RuntimeError(f"Size mismatch for {dest}: got {size}, expected {expected_size}")
    digest = sha256_file(part)
    if expected_sha256 is not None and digest != expected_sha256:
        part.unlink(missing_ok=True)
        raise RuntimeError(f"SHA-256 mismatch for {dest}: got {digest}, expected {expected_sha256}")
    part.replace(dest)
    return {"path": str(dest), "size": size, "sha256": digest, "status": "downloaded"}


def fetch_model_tree_meta(repo: str, rev: str) -> dict[str, dict]:
    meta: dict[str, dict] = {}
    for sub in ["", "configs", "usage", "weights/YOLOv11-S", "weights/DAMO-YOLO-T", "weights/RT-DETRv2-S"]:
        url = f"https://huggingface.co/api/models/{repo}/tree/{rev}" + (f"/{sub}" if sub else "")
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=30) as resp:
            for item in json.loads(resp.read().decode("utf-8")):
                if item.get("type") == "file":
                    meta[item["path"]] = item
    return meta


def main() -> int:
    parser = argparse.ArgumentParser(description="Download UVH-26 MV annotations and benchmark checkpoints.")
    parser.add_argument("--root", type=Path, default=Path("ai"), help="Path to ai/ directory.")
    parser.add_argument("--skip-weights", action="store_true", help="Only download annotations and configs.")
    parser.add_argument("--skip-annotations", action="store_true", help="Only download model configs and checkpoints.")
    args = parser.parse_args()

    results = {"dataset_repo": DATASET_REPO, "dataset_revision": DATASET_REV, "model_repo": MODEL_REPO, "model_revision": MODEL_REV, "annotations": [], "models": []}

    if not args.skip_annotations:
        ann_root = args.root / "dataset" / "raw" / "uvh26"
        for rel in DATASET_METADATA_FILES:
            url = f"https://huggingface.co/datasets/{DATASET_REPO}/resolve/{DATASET_REV}/{rel}"
            dest = ann_root / rel
            print(f"[ann] {rel} ...", flush=True)
            info = download_file(url, dest)
            info["repo_path"] = rel
            info["url"] = url
            results["annotations"].append(info)
            print(f"  -> {info['status']} ({info['size']/1024/1024:.2f} MB) sha256={info['sha256'][:12]}...", flush=True)

    if not args.skip_weights:
        model_root = args.root / "models" / "uvh26_mv"
        tree_meta = fetch_model_tree_meta(MODEL_REPO, MODEL_REV)
        for rel in MODEL_FILES:
            url = f"https://huggingface.co/{MODEL_REPO}/resolve/{MODEL_REV}/{rel}"
            dest = model_root / rel
            item = tree_meta.get(rel, {})
            exp_size = item.get("size")
            exp_sha = (item.get("lfs") or {}).get("oid")
            print(f"[model] {rel} ...", flush=True)
            info = download_file(url, dest, expected_sha256=exp_sha, expected_size=exp_size)
            info["repo_path"] = rel
            info["url"] = url
            info["expected_lfs_sha256"] = exp_sha
            results["models"].append(info)
            print(f"  -> {info['status']} ({info['size']/1024/1024:.2f} MB) sha256={info['sha256'][:12]}...", flush=True)

    manifest_path = args.root / "dataset" / "raw" / "uvh26" / "download_assets_manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote manifest: {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
