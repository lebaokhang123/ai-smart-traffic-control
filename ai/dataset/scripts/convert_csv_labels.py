"""Convert canonical Smart Traffic CSV annotations to YOLO and/or COCO format.

Uses annotations_train.csv, annotations_val.csv, and dataset_manifest.csv as the
single source of truth shared across YOLO11-S, DAMO-YOLO-T, and RT-DETRv2-S.
Only exports images whose manifest row has status == 'ready' (physically present and valid).
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path


def load_classes(mapping_path: Path) -> list[dict]:
    cfg = json.loads(mapping_path.read_text(encoding="utf-8"))
    return sorted(cfg["target_classes"], key=lambda c: int(c["id"]))


def load_ready_manifest(manifest_csv: Path, split: str) -> list[dict]:
    rows = []
    with manifest_csv.open("r", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["split"] == split and r["status"] == "ready":
                rows.append(r)
    return rows


def load_annotations_by_image(ann_csv: Path) -> dict[int, list[dict]]:
    grouped: dict[int, list[dict]] = defaultdict(list)
    with ann_csv.open("r", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            grouped[int(r["image_id"])].append(r)
    return grouped


def export_yolo(
    repo_root: Path,
    split: str,
    ready_rows: list[dict],
    anns_by_img: dict[int, list[dict]],
    out_dir: Path,
    classes: list[dict],
) -> dict:
    img_dir = out_dir / "images" / split
    lbl_dir = out_dir / "labels" / split
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    exported_images = 0
    exported_boxes = 0
    empty_labels = 0
    missing_files = 0

    for row in ready_rows:
        iid = int(row["image_id"])
        src_path = repo_root / row["image_path"]
        if not src_path.exists():
            missing_files += 1
            continue
        w = float(row["image_width"])
        h = float(row["image_height"])
        stem = f"uvh26_{split}_{iid}"

        dst_img = img_dir / f"{stem}{src_path.suffix}"
        if not dst_img.exists():
            try:
                dst_img.hardlink_to(src_path)
            except OSError:
                dst_img.write_bytes(src_path.read_bytes())

        lines = []
        for ann in anns_by_img.get(iid, []):
            cid = int(ann["class_id"])
            xmin = float(ann["xmin"])
            ymin = float(ann["ymin"])
            xmax = float(ann["xmax"])
            ymax = float(ann["ymax"])
            cx = ((xmin + xmax) / 2.0) / w
            cy = ((ymin + ymax) / 2.0) / h
            bw = (xmax - xmin) / w
            bh = (ymax - ymin) / h
            lines.append(f"{cid} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
            exported_boxes += 1

        (lbl_dir / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        if not lines:
            empty_labels += 1
        exported_images += 1

    yaml_lines = [
        "# Generated from canonical CSV dataset (convert_csv_labels.py)",
        f"path: {out_dir.relative_to(repo_root).as_posix()}",
        "train: images/train",
        "val: images/val",
        f"nc: {len(classes)}",
        "names:",
    ]
    for c in classes:
        yaml_lines.append(f"  {c['id']}: {c['name']}")
    (out_dir / "data.yaml").write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")

    return {"images": exported_images, "boxes": exported_boxes, "empty_label_files": empty_labels, "missing_files": missing_files}


def export_coco(
    split: str,
    ready_rows: list[dict],
    anns_by_img: dict[int, list[dict]],
    out_dir: Path,
    classes: list[dict],
) -> dict:
    ann_out = out_dir / "annotations"
    ann_out.mkdir(parents=True, exist_ok=True)

    coco_images = []
    coco_anns = []
    ann_seq = 1
    for row in ready_rows:
        iid = int(row["image_id"])
        coco_images.append({
            "id": iid,
            "file_name": row["image_path"],
            "width": int(row["image_width"]),
            "height": int(row["image_height"]),
            "source": row["source"],
        })
        for ann in anns_by_img.get(iid, []):
            xmin = float(ann["xmin"])
            ymin = float(ann["ymin"])
            xmax = float(ann["xmax"])
            ymax = float(ann["ymax"])
            bw = round(xmax - xmin, 2)
            bh = round(ymax - ymin, 2)
            coco_anns.append({
                "id": ann_seq,
                "image_id": iid,
                "category_id": int(ann["class_id"]),
                "bbox": [round(xmin, 2), round(ymin, 2), bw, bh],
                "area": round(bw * bh, 2),
                "iscrowd": 0,
            })
            ann_seq += 1

    payload = {
        "info": {
            "description": f"Smart Traffic {split} converted from canonical CSV",
            "version": "1.0",
        },
        "categories": [{"id": int(c["id"]), "name": c["name"], "supercategory": "vehicle"} for c in classes],
        "images": coco_images,
        "annotations": coco_anns,
    }
    out_file = ann_out / f"instances_{split}_from_csv.json"
    out_file.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return {"file": str(out_file), "images": len(coco_images), "boxes": len(coco_anns)}


def main() -> int:
    parser = argparse.ArgumentParser(description="Convert canonical CSV dataset to YOLO and/or COCO.")
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    parser.add_argument("--csv-dir", type=Path, default=Path("ai/dataset/processed/csv_v1"))
    parser.add_argument("--mapping", type=Path, default=Path("ai/dataset/configs/classes_v1.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("ai/dataset/processed/exported_from_csv_v1"))
    parser.add_argument("--format", choices=["yolo", "coco", "both"], default="both")
    args = parser.parse_args()

    repo_root = args.repo_root.resolve()
    csv_dir = repo_root / args.csv_dir
    out_dir = repo_root / args.out_dir
    classes = load_classes(repo_root / args.mapping)
    manifest_csv = csv_dir / "dataset_manifest.csv"

    report = {"format": args.format, "csv_dir": str(args.csv_dir), "out_dir": str(args.out_dir), "splits": {}}
    for split in ("train", "val"):
        ready = load_ready_manifest(manifest_csv, split)
        anns = load_annotations_by_image(csv_dir / f"annotations_{split}.csv")
        split_rep = {}
        if args.format in ("yolo", "both"):
            split_rep["yolo"] = export_yolo(repo_root, split, ready, anns, out_dir, classes)
        if args.format in ("coco", "both"):
            split_rep["coco"] = export_coco(split, ready, anns, out_dir, classes)
        report["splits"][split] = split_rep

    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
