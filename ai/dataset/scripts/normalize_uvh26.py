"""Normalize downloaded UVH-26 MV subset into 4-class COCO, YOLO labels, manifest, and visual checks.

Keeps raw data intact. Resolves class mapping strictly from category names in the
actual COCO JSON file. Records out-of-scope annotations separately so they are not
silently turned into false negatives.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageDraw

COLORS = {
    0: (255, 165, 0),   # motorcycle - orange
    1: (0, 200, 255),   # car - cyan
    2: (50, 220, 80),   # bus - green
    3: (255, 60, 80),   # truck - red
}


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


def resolve_raw_path(raw_root: Path, split_dir: str, file_name: str) -> Path:
    fn = file_name.replace("\\", "/").lstrip("/")
    rel = f"{split_dir}/{fn}" if fn.startswith("data/") else f"{split_dir}/data/{fn}"
    return raw_root / rel


def check_and_clip_bbox(bbox: list[float], img_w: int, img_h: int) -> tuple[list[float] | None, list[str]]:
    issues = []
    if len(bbox) != 4:
        return None, ["invalid_bbox_len"]
    x, y, w, h = [float(v) for v in bbox]
    if w <= 0 or h <= 0:
        return None, ["non_positive_wh"]
    x2, y2 = x + w, y + h
    if x < 0 or y < 0 or x2 > img_w or y2 > img_h:
        issues.append("out_of_bounds_clipped")
        x = max(0.0, min(x, float(img_w)))
        y = max(0.0, min(y, float(img_h)))
        x2 = max(0.0, min(x2, float(img_w)))
        y2 = max(0.0, min(y2, float(img_h)))
        w = x2 - x
        h = y2 - y
        if w <= 0 or h <= 0:
            return None, issues + ["degenerate_after_clip"]
    return [round(x, 2), round(y, 2), round(w, 2), round(h, 2)], issues


def process_split(
    split: str,
    raw_root: Path,
    proc_root: Path,
    mapping_path: Path,
    selection_path: Path,
    visual_dir: Path,
    max_visuals: int = 12,
    seed: int = 42,
) -> dict:
    src_to_target, id_to_name, map_ver = load_mapping(mapping_path)
    split_dir = "UVH-26-Train" if split == "train" else "UVH-26-Val"
    json_name = "UVH-26-MV-Train.json" if split == "train" else "UVH-26-MV-Val.json"
    coco_path = raw_root / split_dir / json_name

    coco = json.loads(coco_path.read_text(encoding="utf-8"))
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    selected_ids = {img["id"] for img in selection["images"]}

    cat_id_to_name = {c["id"]: c["name"] for c in coco["categories"]}
    cat_id_to_target: dict[int, int] = {}
    ignored_cat_names: set[str] = set()
    for cid, name in cat_id_to_name.items():
        if name in src_to_target:
            cat_id_to_target[cid] = src_to_target[name]
        else:
            ignored_cat_names.add(name)

    anns_by_img: dict[int, list[dict]] = defaultdict(list)
    for ann in coco["annotations"]:
        if ann["image_id"] in selected_ids:
            anns_by_img[ann["image_id"]].append(ann)

    yolo_img_dir = proc_root / "images" / split
    yolo_lbl_dir = proc_root / "labels" / split
    coco_out_dir = proc_root / "annotations"
    for d in (yolo_img_dir, yolo_lbl_dir, coco_out_dir):
        d.mkdir(parents=True, exist_ok=True)

    out_images = []
    out_annotations = []
    manifest_rows = []
    sha_set = set()
    file_name_set = set()

    issue_counts = Counter()
    raw_cat_counts = Counter()
    target_cat_counts = Counter()
    oos_cat_counts = Counter()
    images_with_oos = 0
    zero_target_images = 0
    zero_target_with_oos = 0
    zero_raw_images = 0
    ann_id_seq = 1

    # Track visual candidates
    candidates_by_class: dict[int, list[tuple[Path, list[tuple[int, list[float]]], str]]] = defaultdict(list)
    crowded_candidates: list[tuple[int, Path, list[tuple[int, list[float]]], str]] = []
    empty_candidates: list[tuple[Path, list[tuple[int, list[float]]], str]] = []

    missing_images = []
    corrupt_images = []
    duplicate_checksums_within_split = 0

    for img in selection["images"]:
        iid = img["id"]
        fn = img["file_name"]
        rel = img.get("repo_path")
        src_path = (raw_root / rel) if rel else resolve_raw_path(raw_root, split_dir, fn)
        if not src_path.exists():
            missing_images.append(fn)
            issue_counts["missing_image_file"] += 1
            continue
        try:
            with Image.open(src_path) as im:
                actual_w, actual_h = im.size
                im.verify()
        except Exception:
            corrupt_images.append(fn)
            issue_counts["corrupt_image"] += 1
            continue

        if img.get("width") and img.get("height") and (actual_w != img["width"] or actual_h != img["height"]):
            issue_counts["size_mismatch_json_vs_file"] += 1

        digest = sha256_file(src_path)
        if digest in sha_set:
            duplicate_checksums_within_split += 1
            issue_counts["duplicate_sha256_in_split"] += 1
        sha_set.add(digest)
        file_name_set.add(fn)

        # Infer optional shard/folder token from UVH-26 repo_path if present
        parts = Path(rel).parts if rel else Path(fn).parts
        folder_id = parts[-2] if len(parts) >= 2 else "unknown"

        raw_anns = anns_by_img.get(iid, [])
        if not raw_anns:
            zero_raw_images += 1

        seen_boxes = set()
        img_target_boxes: list[tuple[int, list[float]]] = []
        img_oos_count = 0
        img_oos_names = []

        for ann in raw_anns:
            cid = ann["category_id"]
            cname = cat_id_to_name.get(cid, f"UNKNOWN_{cid}")
            raw_cat_counts[cname] += 1

            if cid not in cat_id_to_target:
                img_oos_count += 1
                oos_cat_counts[cname] += 1
                img_oos_names.append(cname)
                continue

            tid = cat_id_to_target[cid]
            clipped, b_issues = check_and_clip_bbox(ann["bbox"], actual_w, actual_h)
            for bi in b_issues:
                issue_counts[bi] += 1
            if clipped is None:
                continue

            dup_key = (tid, round(clipped[0]), round(clipped[1]), round(clipped[2]), round(clipped[3]))
            if dup_key in seen_boxes:
                issue_counts["duplicate_annotation_box"] += 1
                continue
            seen_boxes.add(dup_key)

            x, y, w, h = clipped
            out_annotations.append({
                "id": ann_id_seq,
                "image_id": iid,
                "category_id": tid,
                "bbox": clipped,
                "area": round(w * h, 2),
                "iscrowd": int(ann.get("iscrowd", 0)),
                "source_category_id": cid,
                "source_category_name": cname,
            })
            ann_id_seq += 1
            target_cat_counts[id_to_name[tid]] += 1
            img_target_boxes.append((tid, clipped))

        if img_oos_count > 0:
            images_with_oos += 1
        if len(img_target_boxes) == 0:
            zero_target_images += 1
            if img_oos_count > 0:
                zero_target_with_oos += 1

        # Record processed COCO image
        out_images.append({
            "id": iid,
            "file_name": fn,
            "width": actual_w,
            "height": actual_h,
            "source": "UVH-26-MV",
            "out_of_scope_count": img_oos_count,
        })

        # Write YOLO label file (use unique flat stem based on image_id)
        yolo_stem = f"uvh26_{split}_{iid}"
        lbl_lines = []
        for tid, (x, y, w, h) in img_target_boxes:
            cx = (x + w / 2.0) / actual_w
            cy = (y + h / 2.0) / actual_h
            nw = w / actual_w
            nh = h / actual_h
            lbl_lines.append(f"{tid} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")
        (yolo_lbl_dir / f"{yolo_stem}.txt").write_text("\n".join(lbl_lines) + ("\n" if lbl_lines else ""), encoding="utf-8")

        # Hardlink or copy image into YOLO dir to avoid wasting disk space
        yolo_img_path = yolo_img_dir / f"{yolo_stem}{src_path.suffix}"
        if not yolo_img_path.exists():
            try:
                yolo_img_path.hardlink_to(src_path)
            except OSError:
                yolo_img_path.write_bytes(src_path.read_bytes())

        manifest_rows.append({
            "source": "UVH-26-MV",
            "image_id": iid,
            "file_name": fn,
            "yolo_stem": yolo_stem,
            "camera_id": "unknown_public_uvh26",
            "video_id": "unknown_public_uvh26",
            "session_id": f"uvh26_shard_{folder_id}",
            "split": split,
            "width": actual_w,
            "height": actual_h,
            "checksum": digest,
            "label_version": f"uvh26-mv-4cls-v{map_ver}",
            "target_box_count": len(img_target_boxes),
            "out_of_scope_count": img_oos_count,
            "out_of_scope_labels": ";".join(sorted(set(img_oos_names))),
        })

        present_classes = {t for t, _ in img_target_boxes}
        for tid in present_classes:
            if len(candidates_by_class[tid]) < 30:
                candidates_by_class[tid].append((src_path, img_target_boxes, f"{split}_{iid}"))
        if len(img_target_boxes) >= 12:
            crowded_candidates.append((len(img_target_boxes), src_path, img_target_boxes, f"{split}_{iid}"))
        if len(img_target_boxes) == 0 and len(empty_candidates) < 20:
            empty_candidates.append((src_path, img_target_boxes, f"{split}_{iid}"))

    # Save normalized COCO JSON
    coco_out = {
        "info": {
            "description": f"UVH-26-MV {split} normalized to 4 target classes",
            "version": f"1.0-mapping-{map_ver}",
            "source_repo": selection.get("dataset_repo"),
            "source_revision": selection.get("dataset_revision"),
            "note": "Public UVH-26 validation split is NOT the paper's 400-image gold test set.",
            "ignored_categories": sorted(ignored_cat_names),
        },
        "categories": [{"id": cid, "name": name, "supercategory": "vehicle"} for cid, name in sorted(id_to_name.items())],
        "images": out_images,
        "annotations": out_annotations,
    }
    coco_out_path = coco_out_dir / f"instances_{split}_4cls.json"
    coco_out_path.write_text(json.dumps(coco_out, indent=2, ensure_ascii=False), encoding="utf-8")

    # Save manifest CSV
    manifest_dir = proc_root.parent / "manifests"
    manifest_dir.mkdir(parents=True, exist_ok=True)
    manifest_csv = manifest_dir / f"uvh26_mv_{split}_manifest.csv"
    fieldnames = list(manifest_rows[0].keys()) if manifest_rows else []
    with manifest_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(manifest_rows)

    # Save visual bbox samples
    visual_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    chosen_visuals: list[tuple[str, Path, list[tuple[int, list[float]]], str]] = []
    for tid in sorted(id_to_name.keys()):
        pool = candidates_by_class[tid]
        if pool:
            rng.shuffle(pool)
            src_p, boxes, tag = pool[0]
            chosen_visuals.append((f"class_{id_to_name[tid]}", src_p, boxes, tag))
    if crowded_candidates:
        crowded_candidates.sort(key=lambda x: x[0], reverse=True)
        _, src_p, boxes, tag = crowded_candidates[0]
        chosen_visuals.append(("crowded", src_p, boxes, tag))
    if empty_candidates:
        src_p, boxes, tag = empty_candidates[0]
        chosen_visuals.append(("zero_target", src_p, boxes, tag))

    saved_visuals = []
    for label, src_p, boxes, tag in chosen_visuals[:max_visuals]:
        with Image.open(src_p) as im:
            rgb = im.convert("RGB")
            draw = ImageDraw.Draw(rgb)
            for tid, (x, y, w, h) in boxes:
                color = COLORS.get(tid, (255, 255, 255))
                draw.rectangle([x, y, x + w, y + h], outline=color, width=2)
                draw.text((x + 2, max(0, y - 12)), id_to_name[tid], fill=color)
            out_img = visual_dir / f"{split}_{label}_{tag}.jpg"
            rgb.save(out_img, format="JPEG", quality=90)
            saved_visuals.append(str(out_img))

    return {
        "split": split,
        "source_json": str(coco_path),
        "selection_file": str(selection_path),
        "normalized_coco": str(coco_out_path),
        "manifest_csv": str(manifest_csv),
        "total_selected": len(selected_ids),
        "valid_images": len(out_images),
        "missing_images": len(missing_images),
        "corrupt_images": len(corrupt_images),
        "duplicate_checksums_within_split": duplicate_checksums_within_split,
        "total_target_boxes": len(out_annotations),
        "target_class_counts": dict(target_cat_counts),
        "raw_category_counts": dict(raw_cat_counts),
        "out_of_scope_category_counts": dict(oos_cat_counts),
        "ignored_category_names": sorted(ignored_cat_names),
        "images_with_out_of_scope": images_with_oos,
        "zero_target_images": zero_target_images,
        "zero_target_with_out_of_scope": zero_target_with_oos,
        "zero_raw_annotation_images": zero_raw_images,
        "issues": dict(issue_counts),
        "visual_samples": saved_visuals,
        "_sha_set": sha_set,
        "_file_names": file_name_set,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Normalize UVH-26 MV subset.")
    parser.add_argument("--root", type=Path, default=Path("ai"))
    parser.add_argument("--train-selection", type=Path, required=True)
    parser.add_argument("--val-selection", type=Path, required=True)
    parser.add_argument("--mapping", type=Path, default=Path("ai/dataset/configs/classes_v1.json"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    raw_root = args.root / "dataset" / "raw" / "uvh26"
    proc_root = args.root / "dataset" / "processed" / "uvh26_mv_4cls_v1"
    visual_dir = args.root / "dataset" / "visual_samples"

    train_stats = process_split("train", raw_root, proc_root, args.mapping, args.train_selection, visual_dir, seed=args.seed)
    val_stats = process_split("val", raw_root, proc_root, args.mapping, args.val_selection, visual_dir, seed=args.seed)

    # Leakage check
    sha_overlap = sorted(train_stats.pop("_sha_set") & val_stats.pop("_sha_set"))
    fn_overlap = sorted(train_stats.pop("_file_names") & val_stats.pop("_file_names"))

    summary = {
        "dataset_version": "uvh26_mv_4cls_v1",
        "mapping_file": str(args.mapping),
        "seed": args.seed,
        "leakage_check": {
            "exact_sha256_overlap_count": len(sha_overlap),
            "exact_filename_overlap_count": len(fn_overlap),
            "exact_sha256_overlap_sample": sha_overlap[:10],
            "exact_filename_overlap_sample": fn_overlap[:10],
            "limitation": "Public UVH-26 JSON does not provide camera_id or video_id metadata; near-duplicate frame/camera grouping cannot be fully guaranteed beyond official train/val separation and SHA-256 checks.",
        },
        "splits": {"train": train_stats, "val": val_stats},
    }

    summary_path = proc_root / "dataset_stats.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # Write YOLO dataset yaml (relative path for portability to Colab)
    yaml_text = "\n".join([
        "# Smart Traffic AI - UVH-26-MV 4-class subset v1",
        "# Generated by ai/scripts/normalize_uvh26.py",
        "# On Colab, update `path` to your extracted dataset directory.",
        "path: ai/dataset/processed/uvh26_mv_4cls_v1",
        "train: images/train",
        "val: images/val",
        "nc: 4",
        "names:",
        "  0: motorcycle",
        "  1: car",
        "  2: bus",
        "  3: truck",
        "",
    ])
    (proc_root / "data.yaml").write_text(yaml_text, encoding="utf-8")

    print(f"Wrote stats: {summary_path}")
    print(f"Train: valid={train_stats['valid_images']}, boxes={train_stats['total_target_boxes']}, classes={train_stats['target_class_counts']}")
    print(f"Val:   valid={val_stats['valid_images']}, boxes={val_stats['total_target_boxes']}, classes={val_stats['target_class_counts']}")
    print(f"Leakage SHA overlap={len(sha_overlap)}, filename overlap={len(fn_overlap)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
