"""Build an exact file_name -> repo_path index from Hugging Face API and download a UVH-26 subset.

Because UVH-26 COCO JSON stores bare filenames (e.g. '356278.png') while the HF dataset
repo stores them under shard folders (e.g. 'UVH-26-Train/data/012/356278.png'), this
script caches the exact repo path index locally before downloading.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import threading
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from PIL import Image

DATASET_REPO = "iisc-aim/UVH-26"
DATASET_REV = "59f82c57821e8a54dc40bc1f42e83909dbad0b70"
USER_AGENT = "SmartTraffic-D01-D02/1.0"


def load_mapping(path: Path) -> tuple[dict[str, int], dict[int, str]]:
    cfg = json.loads(path.read_text(encoding="utf-8"))
    name_to_id = {c["name"]: c["id"] for c in cfg["target_classes"]}
    src_to_target = {k: name_to_id[v] for k, v in cfg["uvh26_name_to_target"].items()}
    id_to_name = {c["id"]: c["name"] for c in cfg["target_classes"]}
    return src_to_target, id_to_name


def get_or_build_repo_index(index_path: Path) -> dict[str, dict[str, str]]:
    """Return {'train': {basename: repo_path}, 'val': {basename: repo_path}}."""
    if index_path.exists():
        data = json.loads(index_path.read_text(encoding="utf-8"))
        if data.get("revision") == DATASET_REV and "train" in data and "val" in data:
            return {"train": data["train"], "val": data["val"]}

    print(f"Fetching file index from Hugging Face API for {DATASET_REPO}@{DATASET_REV[:12]} ...", flush=True)
    url = f"https://huggingface.co/api/datasets/{DATASET_REPO}/revision/{DATASET_REV}"
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=60) as resp:
        meta = json.loads(resp.read().decode("utf-8"))

    train_map: dict[str, str] = {}
    val_map: dict[str, str] = {}
    for sib in meta.get("siblings", []):
        rf = sib.get("rfilename", "")
        if rf.startswith("UVH-26-Train/data/") and rf.lower().endswith((".png", ".jpg", ".jpeg")):
            train_map[Path(rf).name] = rf
        elif rf.startswith("UVH-26-Val/data/") and rf.lower().endswith((".png", ".jpg", ".jpeg")):
            val_map[Path(rf).name] = rf

    payload = {
        "dataset_repo": DATASET_REPO,
        "revision": DATASET_REV,
        "train_count": len(train_map),
        "val_count": len(val_map),
        "train": train_map,
        "val": val_map,
    }
    index_path.parent.mkdir(parents=True, exist_ok=True)
    index_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    print(f"Cached repo index: train={len(train_map)}, val={len(val_map)} -> {index_path}", flush=True)
    return {"train": train_map, "val": val_map}


def select_images(
    coco_path: Path,
    repo_map: dict[str, str],
    src_to_target: dict[str, int],
    n_target: int,
    seed: int,
) -> tuple[list[dict], dict]:
    coco = json.loads(coco_path.read_text(encoding="utf-8"))
    cat_id_to_name = {c["id"]: c["name"] for c in coco["categories"]}
    cat_id_to_target = {
        cid: src_to_target[name]
        for cid, name in cat_id_to_name.items()
        if name in src_to_target
    }

    img_by_id = {}
    missing_from_index = 0
    for img in coco["images"]:
        base = Path(img["file_name"]).name
        if base in repo_map:
            entry = dict(img)
            entry["repo_path"] = repo_map[base]
            img_by_id[img["id"]] = entry
        else:
            missing_from_index += 1

    img_classes: dict[int, set[int]] = defaultdict(set)
    img_target_counts: Counter[int] = Counter()

    for ann in coco["annotations"]:
        iid = ann["image_id"]
        if iid not in img_by_id:
            continue
        cid = ann["category_id"]
        if cid in cat_id_to_target:
            tid = cat_id_to_target[cid]
            img_classes[iid].add(tid)
            img_target_counts[iid] += 1

    all_ids = sorted(img_by_id.keys())
    rng = random.Random(seed)

    bus_ids = [i for i in all_ids if 2 in img_classes[i]]
    truck_ids = [i for i in all_ids if 3 in img_classes[i]]
    moto_ids = [i for i in all_ids if 0 in img_classes[i]]
    car_ids = [i for i in all_ids if 1 in img_classes[i]]
    empty_target_ids = [i for i in all_ids if img_target_counts[i] == 0]

    for bucket in (bus_ids, truck_ids, moto_ids, car_ids, empty_target_ids):
        rng.shuffle(bucket)

    selected: list[int] = []
    seen: set[int] = set()

    def add_up_to(bucket: list[int], limit: int) -> None:
        added = 0
        for iid in bucket:
            if len(selected) >= n_target or added >= limit:
                break
            if iid not in seen:
                seen.add(iid)
                selected.append(iid)
                added += 1

    # Balanced priority quotas so bus & truck are well represented alongside moto/car and empty-target scenes
    add_up_to(bus_ids, max(5, int(n_target * 0.25)))
    add_up_to(truck_ids, max(5, int(n_target * 0.25)))
    add_up_to(empty_target_ids, max(2, int(n_target * 0.03)))
    add_up_to(moto_ids, max(5, int(n_target * 0.25)))
    add_up_to(car_ids, max(5, int(n_target * 0.25)))

    remaining = [i for i in all_ids if i not in seen]
    rng.shuffle(remaining)
    add_up_to(remaining, n_target - len(selected))

    selected_images = [img_by_id[i] for i in sorted(selected)]
    summary = {
        "source_json": str(coco_path),
        "total_images_in_json": len(coco["images"]),
        "missing_from_hf_index": missing_from_index,
        "total_annotations_in_split": len(coco["annotations"]),
        "categories_in_json": cat_id_to_name,
        "selected_count": len(selected_images),
        "seed": seed,
        "available_buckets": {
            "with_motorcycle": len(moto_ids),
            "with_car": len(car_ids),
            "with_bus": len(bus_ids),
            "with_truck": len(truck_ids),
            "zero_target_objects": len(empty_target_ids),
        },
    }
    return selected_images, summary


def is_valid_image(path: Path) -> bool:
    try:
        with Image.open(path) as img:
            img.verify()
        return True
    except Exception:
        return False


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download_one(url: str, dest: Path, retries: int = 3) -> dict:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0 and is_valid_image(dest):
        return {"path": str(dest), "size": dest.stat().st_size, "sha256": sha256_file(dest), "status": "skipped_valid"}

    part = dest.with_suffix(dest.suffix + ".part")
    last_err = None
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=45) as resp:
                data = resp.read()
            part.write_bytes(data)
            if not is_valid_image(part):
                raise RuntimeError("Downloaded file failed PIL image.verify()")
            part.replace(dest)
            return {"path": str(dest), "size": len(data), "sha256": sha256_file(dest), "status": "downloaded"}
        except (urllib.error.URLError, TimeoutError, OSError, RuntimeError) as exc:
            last_err = exc
            part.unlink(missing_ok=True)
            time.sleep(min(1.5**attempt, 6))
    return {"path": str(dest), "status": "failed", "error": str(last_err)}


def main() -> int:
    parser = argparse.ArgumentParser(description="Select and download UVH-26 image subset.")
    parser.add_argument("--root", type=Path, default=Path("ai"), help="Path to ai/ directory.")
    parser.add_argument("--split", choices=["train", "val"], required=True)
    parser.add_argument("--count", type=int, required=True, help="Number of images to select and download.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--mapping", type=Path, default=Path("ai/dataset/configs/classes_v1.json"))
    parser.add_argument("--list-only", action="store_true", help="Only write selection JSON, do not download.")
    args = parser.parse_args()

    split_dir = "UVH-26-Train" if args.split == "train" else "UVH-26-Val"
    json_name = "UVH-26-MV-Train.json" if args.split == "train" else "UVH-26-MV-Val.json"
    raw_root = args.root / "dataset" / "raw" / "uvh26"
    coco_path = raw_root / split_dir / json_name
    sel_dir = args.root / "dataset" / "manifests"
    index_path = sel_dir / "uvh26_repo_index.json"

    repo_index = get_or_build_repo_index(index_path)
    src_to_target, _ = load_mapping(args.mapping)
    selected_images, summary = select_images(coco_path, repo_index[args.split], src_to_target, args.count, args.seed)

    sel_dir.mkdir(parents=True, exist_ok=True)
    sel_path = sel_dir / f"uvh26_mv_{args.split}_selection_n{args.count}_s{args.seed}.json"
    sel_payload = {
        "dataset_repo": DATASET_REPO,
        "dataset_revision": DATASET_REV,
        "split": args.split,
        "summary": summary,
        "images": selected_images,
    }
    sel_path.write_text(json.dumps(sel_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[{args.split}] Selected {len(selected_images)} images (seed={args.seed}, missing_idx={summary['missing_from_hf_index']}) -> {sel_path}", flush=True)
    print(f"  buckets: {summary['available_buckets']}", flush=True)

    if args.list_only:
        return 0

    lock = threading.Lock()
    done = 0
    stats = Counter()
    failures = []
    t0 = time.time()

    def task(img: dict) -> tuple[dict, dict]:
        rel = img["repo_path"]
        url = f"https://huggingface.co/datasets/{DATASET_REPO}/resolve/{DATASET_REV}/{rel}"
        dest = raw_root / rel
        res = download_one(url, dest)
        res["image_id"] = img["id"]
        res["file_name"] = img["file_name"]
        res["repo_path"] = rel
        return img, res

    dl_records = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(task, img) for img in selected_images]
        for fut in as_completed(futs):
            _, res = fut.result()
            dl_records.append(res)
            with lock:
                done += 1
                stats[res["status"]] += 1
                if res["status"] == "failed":
                    failures.append(res)
                if done % 100 == 0 or done == len(selected_images):
                    elapsed = time.time() - t0
                    print(f"  progress {done}/{len(selected_images)} | {dict(stats)} | {elapsed:.1f}s", flush=True)

    log_path = sel_dir / f"uvh26_mv_{args.split}_download_n{args.count}_s{args.seed}.json"
    log_path.write_text(
        json.dumps({"split": args.split, "stats": dict(stats), "failures": failures, "records": dl_records}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"[{args.split}] Done: {dict(stats)} | failures={len(failures)} | log={log_path}", flush=True)
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
