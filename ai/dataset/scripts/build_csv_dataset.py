"""Build canonical CSV annotations and dataset manifest from UVH-26-MV JSON.

Outputs inside ai/dataset/processed/csv_v1/:
- annotations_train.csv   (only valid bboxes for EXISTING downloaded train images)
- annotations_val.csv     (only valid bboxes for EXISTING downloaded val images)
- dataset_manifest.csv    (tracks both downloaded/ready images AND selected-but-not-downloaded images,
                           plus zero-target images, SHA-256, and out-of-scope counts)
- csv_build_summary.json  (exact counts, validation checks, leakage check, and explicit status)

Required annotation CSV columns:
  image_id,image_path,image_width,image_height,class_id,class_name,xmin,ymin,xmax,ymax,split
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

ANNOTATION_COLUMNS = [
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

MANIFEST_COLUMNS = [
    "source",
    "split",
    "image_id",
    "file_name",
    "image_path",
    "file_exists",
    "is_valid_image",
    "selected_target",
    "status",
    "camera_id",
    "video_id",
    "session_id",
    "image_width",
    "image_height",
    "checksum",
    "label_version",
    "target_box_count",
    "out_of_scope_count",
    "out_of_scope_labels",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_mapping(path: Path) -> tuple[dict[str, int], dict[int, str], str]:
    cfg = json.loads(path.read_text(encoding="utf-8"))
    name_to_id = {c["name"]: c["id"] for c in cfg["target_classes"]}
    id_to_name = {c["id"]: c["name"] for c in cfg["target_classes"]}
    src_to_target = {k: name_to_id[v] for k, v in cfg["uvh26_name_to_target"].items()}
    return src_to_target, id_to_name, cfg.get("mapping_version", "1.0")


def validate_and_clip_xyxy(bbox: list[float], img_w: int, img_h: int) -> tuple[tuple[float, float, float, float] | None, list[str]]:
    issues = []
    if len(bbox) != 4:
        return None, ["invalid_bbox_len"]
    x, y, w, h = [float(v) for v in bbox]
    if w <= 0 or h <= 0:
        return None, ["non_positive_wh"]
    xmin, ymin, xmax, ymax = x, y, x + w, y + h
    if xmin < 0 or ymin < 0 or xmax > img_w or ymax > img_h:
        issues.append("out_of_bounds_clipped")
        xmin = max(0.0, min(xmin, float(img_w)))
        ymin = max(0.0, min(ymin, float(img_h)))
        xmax = max(0.0, min(xmax, float(img_w)))
        ymax = max(0.0, min(ymax, float(img_h)))
    if not (0.0 <= xmin < xmax <= float(img_w) and 0.0 <= ymin < ymax <= float(img_h)):
        return None, issues + ["degenerate_xyxy"]
    return (round(xmin, 2), round(ymin, 2), round(xmax, 2), round(ymax, 2)), issues


def process_split(
    split: str,
    repo_root: Path,
    raw_root: Path,
    repo_index_map: dict[str, str],
    selection_path: Path | None,
    mapping_path: Path,
) -> tuple[list[dict], list[dict], dict]:
    src_to_target, id_to_name, map_ver = load_mapping(mapping_path)
    split_dir = "UVH-26-Train" if split == "train" else "UVH-26-Val"
    json_name = "UVH-26-MV-Train.json" if split == "train" else "UVH-26-MV-Val.json"
    coco_path = raw_root / split_dir / json_name

    coco = json.loads(coco_path.read_text(encoding="utf-8"))
    cat_id_to_name = {c["id"]: c["name"] for c in coco["categories"]}
    cat_id_to_target = {
        cid: src_to_target[name]
        for cid, name in cat_id_to_name.items()
        if name in src_to_target
    }

    selected_ids: set[int] = set()
    if selection_path and selection_path.exists():
        sel = json.loads(selection_path.read_text(encoding="utf-8"))
        selected_ids = {int(img["id"]) for img in sel.get("images", [])}

    anns_by_img: dict[int, list[dict]] = defaultdict(list)
    for ann in coco["annotations"]:
        anns_by_img[int(ann["image_id"])].append(ann)

    ann_rows: list[dict] = []
    manifest_rows: list[dict] = []
    issue_counts = Counter()
    class_counts = Counter()
    oos_counts = Counter()
    sha_seen: set[str] = set()
    sha_dups = 0
    zero_target_ready = 0
    corrupt_count = 0
    ready_count = 0
    selected_not_downloaded = 0
    downloaded_not_in_selection = 0
    total_selected_images = len(selected_ids)

    for img in sorted(coco["images"], key=lambda x: int(x["id"])):
        iid = int(img["id"])
        fn = str(img["file_name"])
        base = Path(fn).name
        rel_hf = repo_index_map.get(base)
        abs_path = (raw_root / rel_hf) if rel_hf else None
        exists = bool(abs_path and abs_path.exists())
        is_selected = iid in selected_ids

        # Only include in manifest if selected OR physically downloaded
        if not exists and not is_selected:
            continue

        rel_display = (
            abs_path.relative_to(repo_root).as_posix()
            if abs_path is not None
            else f"ai/dataset/raw/uvh26/{split_dir}/data/{base}"
        )
        folder_id = Path(rel_hf).parts[-2] if rel_hf and len(Path(rel_hf).parts) >= 2 else "unknown"

        raw_anns = anns_by_img.get(iid, [])
        img_w = int(img.get("width") or 0)
        img_h = int(img.get("height") or 0)
        is_valid = False
        checksum = ""

        if exists and abs_path is not None:
            try:
                with Image.open(abs_path) as im:
                    actual_w, actual_h = im.size
                    im.verify()
                if img_w and img_h and (actual_w != img_w or actual_h != img_h):
                    issue_counts["size_mismatch_json_vs_file"] += 1
                img_w, img_h = actual_w, actual_h
                is_valid = True
                checksum = sha256_file(abs_path)
                if checksum in sha_seen:
                    sha_dups += 1
                    issue_counts["duplicate_sha256_in_split"] += 1
                sha_seen.add(checksum)
            except Exception:
                corrupt_count += 1
                issue_counts["corrupt_image"] += 1

        img_oos_names = []
        img_oos_count = 0
        img_target_rows = []
        seen_boxes = set()

        for ann in raw_anns:
            cid = int(ann["category_id"])
            cname = cat_id_to_name.get(cid, f"UNKNOWN_{cid}")
            if cid not in cat_id_to_target:
                img_oos_count += 1
                img_oos_names.append(cname)
                if is_valid:
                    oos_counts[cname] += 1
                continue

            tid = cat_id_to_target[cid]
            if img_w <= 0 or img_h <= 0:
                issue_counts["missing_image_dims"] += 1
                continue
            xyxy, b_issues = validate_and_clip_xyxy(ann["bbox"], img_w, img_h)
            if is_valid:
                for bi in b_issues:
                    issue_counts[bi] += 1
            if xyxy is None:
                continue

            dup_key = (tid, round(xyxy[0]), round(xyxy[1]), round(xyxy[2]), round(xyxy[3]))
            if dup_key in seen_boxes:
                if is_valid:
                    issue_counts["duplicate_annotation_box"] += 1
                continue
            seen_boxes.add(dup_key)

            img_target_rows.append({
                "image_id": iid,
                "image_path": rel_display,
                "image_width": img_w,
                "image_height": img_h,
                "class_id": tid,
                "class_name": id_to_name[tid],
                "xmin": xyxy[0],
                "ymin": xyxy[1],
                "xmax": xyxy[2],
                "ymax": xyxy[3],
                "split": split,
            })

        if is_valid:
            status = "ready"
            ready_count += 1
            if not is_selected and selected_ids:
                downloaded_not_in_selection += 1
            ann_rows.extend(img_target_rows)
            for row in img_target_rows:
                class_counts[row["class_name"]] += 1
            if len(img_target_rows) == 0:
                zero_target_ready += 1
        elif exists and not is_valid:
            status = "corrupt_image"
        else:
            status = "selected_not_downloaded"
            selected_not_downloaded += 1

        manifest_rows.append({
            "source": "UVH-26-MV",
            "split": split,
            "image_id": iid,
            "file_name": fn,
            "image_path": rel_display,
            "file_exists": exists,
            "is_valid_image": is_valid,
            "selected_target": is_selected,
            "status": status,
            "camera_id": "unknown_public_uvh26",
            "video_id": "unknown_public_uvh26",
            "session_id": f"uvh26_shard_{folder_id}",
            "image_width": img_w,
            "image_height": img_h,
            "checksum": checksum,
            "label_version": f"uvh26-mv-4cls-v{map_ver}",
            "target_box_count": len(img_target_rows),
            "out_of_scope_count": img_oos_count,
            "out_of_scope_labels": ";".join(sorted(set(img_oos_names))),
        })

    stats = {
        "split": split,
        "source_json": str(coco_path.relative_to(repo_root).as_posix()),
        "selection_file": str(selection_path.relative_to(repo_root).as_posix()) if selection_path and selection_path.exists() else None,
        "selected_target_count": total_selected_images,
        "downloaded_ready_images": ready_count,
        "downloaded_not_in_selection": downloaded_not_in_selection,
        "selected_not_downloaded_images": selected_not_downloaded,
        "corrupt_images": corrupt_count,
        "zero_target_ready_images": zero_target_ready,
        "duplicate_sha256_within_split": sha_dups,
        "ready_annotation_rows": len(ann_rows),
        "ready_class_counts": dict(class_counts),
        "ready_out_of_scope_counts": dict(oos_counts),
        "issues": dict(issue_counts),
        "all_selected_downloaded": bool(total_selected_images > 0 and selected_not_downloaded == 0),
        "_sha_set": sha_seen,
    }
    return ann_rows, manifest_rows, stats


def write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description="Build canonical CSV annotations and dataset manifest.")
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    parser.add_argument("--mapping", type=Path, default=Path("ai/dataset/configs/classes_v1.json"))
    parser.add_argument("--repo-index", type=Path, default=Path("ai/dataset/manifests/uvh26_repo_index.json"))
    parser.add_argument("--train-selection", type=Path, default=Path("ai/dataset/manifests/uvh26_mv_train_selection_n3000_s42.json"))
    parser.add_argument("--val-selection", type=Path, default=Path("ai/dataset/manifests/uvh26_mv_val_selection_n600_s42.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("ai/dataset/processed/csv_v1"))
    args = parser.parse_args()

    repo_root = args.repo_root.resolve()
    raw_root = repo_root / "ai" / "dataset" / "raw" / "uvh26"
    idx = json.loads((repo_root / args.repo_index).read_text(encoding="utf-8"))

    train_anns, train_manifest, train_stats = process_split(
        "train",
        repo_root,
        raw_root,
        idx["train"],
        repo_root / args.train_selection if args.train_selection else None,
        repo_root / args.mapping,
    )
    val_anns, val_manifest, val_stats = process_split(
        "val",
        repo_root,
        raw_root,
        idx["val"],
        repo_root / args.val_selection if args.val_selection else None,
        repo_root / args.mapping,
    )

    sha_overlap = sorted(train_stats.pop("_sha_set") & val_stats.pop("_sha_set"))

    out_dir = repo_root / args.out_dir
    write_csv(out_dir / "annotations_train.csv", ANNOTATION_COLUMNS, train_anns)
    write_csv(out_dir / "annotations_val.csv", ANNOTATION_COLUMNS, val_anns)
    write_csv(out_dir / "dataset_manifest.csv", MANIFEST_COLUMNS, train_manifest + val_manifest)

    summary = {
        "schema_version": "1.0",
        "csv_dir": str(out_dir.relative_to(repo_root).as_posix()),
        "annotation_columns": ANNOTATION_COLUMNS,
        "manifest_columns": MANIFEST_COLUMNS,
        "leakage_check": {
            "exact_sha256_overlap_train_val": len(sha_overlap),
            "overlap_sample": sha_overlap[:10],
            "note": "Checked across all physically downloaded valid images only.",
        },
        "splits": {"train": train_stats, "val": val_stats},
    }
    (out_dir / "csv_build_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"Wrote CSVs -> {out_dir}")
    print(f"  train: ready={train_stats['downloaded_ready_images']}/{train_stats['selected_target_count']} selected (+{train_stats['downloaded_not_in_selection']} extra pilot), missing={train_stats['selected_not_downloaded_images']}, boxes={train_stats['ready_annotation_rows']}, zero_target={train_stats['zero_target_ready_images']}")
    print(f"  val:   ready={val_stats['downloaded_ready_images']}/{val_stats['selected_target_count']} selected, missing={val_stats['selected_not_downloaded_images']}, boxes={val_stats['ready_annotation_rows']}, zero_target={val_stats['zero_target_ready_images']}")
    print(f"  train/val SHA overlap: {len(sha_overlap)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
