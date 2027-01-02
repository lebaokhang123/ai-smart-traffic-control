# Source-only snapshot of the approved YOLO11-S experiment. Notebook outputs and metadata omitted.

# %% Colab cell 2
import os
import sys
import json
import time
import shutil
from pathlib import Path

IN_COLAB = "google.colab" in sys.modules
if IN_COLAB:
    from google.colab import drive
    drive.mount("/content/drive", force_remount=False)
    DRIVE_ROOT = Path("/content/drive/MyDrive/SmartTraffic_Colab")
    WORK_ROOT = Path("/content/smart_traffic_work")
else:
    # Hỗ trợ chạy kiểm tra nhẹ (smoke test) ngoài Colab
    DRIVE_ROOT = Path.cwd().parent if Path.cwd().name == "colab" else Path.cwd()
    WORK_ROOT = DRIVE_ROOT / "colab" / "_local_work"

# Tìm và nạp module tiện ích dùng chung smart_traffic_colab_utils.py
for candidate_dir in [DRIVE_ROOT / "colab", Path.cwd(), Path("/content")]:
    if (candidate_dir / "smart_traffic_colab_utils.py").exists():
        if str(candidate_dir) not in sys.path:
            sys.path.insert(0, str(candidate_dir))
        break
else:
    raise FileNotFoundError(
        "Không tìm thấy smart_traffic_colab_utils.py! Hãy upload thư mục `colab/` vào "
        "`MyDrive/SmartTraffic_Colab/colab/` theo hướng dẫn trong README.md."
    )

import smart_traffic_colab_utils as stu

PATHS = stu.setup_experiment_paths(DRIVE_ROOT, WORK_ROOT)
print("DRIVE_ROOT:", PATHS["drive_root"])
print("WORK_ROOT :", PATHS["work_root"])
print("RESULTS   :", PATHS["results_dir"])

# %% Colab cell 4
# Cố định cấu hình thực nghiệm công bằng (có thể điều chỉnh EPOCHS / BATCH_SIZE nếu cần)
SEED = 42
IMGSZ = 640
EPOCHS = 30
TRAIN_FP32_V2 = True  # Approved retrain. The CPU checkpoint preflight runs before training.
BATCH_SIZE = 16  # Sẽ tự động kiểm tra VRAM để điều chỉnh nếu GPU nhỏ hơn 12 GB

stu.require_cuda()
stu.set_global_seed(SEED)
ENV_INFO = stu.collect_env_info()
print(json.dumps(ENV_INFO, indent=2, ensure_ascii=False))

if ENV_INFO["gpu_vram_gb"] < 11.0 and BATCH_SIZE > 8:
    print(f"VRAM ({ENV_INFO['gpu_vram_gb']} GB) < 11 GB -> Giảm batch vật lý xuống 8 (sẽ ghi rõ hoặc tích lũy gradient để giữ effective batch).")

# %% Colab cell 6
ENV_INFO["packages"] = stu.install_colab_dependencies("ultralytics==8.3.120")

import torch
import ultralytics
from ultralytics import YOLO
from pycocotools.cocoeval import COCOeval
print("Ultralytics version:", ultralytics.__version__)
print("PyTorch version    :", torch.__version__)

# %% Colab cell 8
import pandas as pd
import matplotlib.pyplot as plt

# Đảm bảo đủ 3.000 ảnh train + 600 ảnh val theo đúng selection JSON (seed=42) và sinh CSV chuẩn
DATASET_SUMMARY = stu.ensure_uvh26_subset_and_csv(
    PATHS,
    workers=16,
    require_full_3000_600=True,
)
print(json.dumps(DATASET_SUMMARY, indent=2, ensure_ascii=False))

ann_train_df = pd.read_csv(PATHS["csv_dir"] / "annotations_train.csv")
ann_val_df = pd.read_csv(PATHS["csv_dir"] / "annotations_val.csv")
manifest_df = pd.read_csv(PATHS["csv_dir"] / "dataset_manifest.csv")

print("\nPhân bố nhãn Train (4 lớp):")
print(ann_train_df["class_name"].value_counts())
print("\nPhân bố nhãn Val (4 lớp):")
print(ann_val_df["class_name"].value_counts())

# Hiển thị trực quan 4 ảnh mẫu cùng bounding box từ CSV chuẩn
sample_imgs = stu.render_sample_grid_from_csv(PATHS["csv_dir"], split="val", num_samples=4, seed=SEED)
fig, axes = plt.subplots(2, 2, figsize=(14, 8))
for ax, im in zip(axes.ravel(), sample_imgs):
    ax.imshow(im)
    ax.axis("off")
plt.suptitle("Kiểm tra trực quan ảnh Validation + Bounding Box từ CSV chuẩn", fontsize=13)
plt.tight_layout()
plt.show()

# %% Colab cell 9
DATA_YAML_PATH = stu.export_yolo_from_csv(PATHS["csv_dir"], PATHS["yolo_dir"])
print("Đã xuất cấu hình YOLO data.yaml tại:", DATA_YAML_PATH)
print(DATA_YAML_PATH.read_text(encoding="utf-8"))

# %% Colab cell 11
MODEL_KEY = "yolo11s"
PRETRAIN_CKPT = stu.ensure_checkpoint(MODEL_KEY, PATHS["models_dir"])
print("Checkpoint gốc:", PRETRAIN_CKPT, "| Dung lượng (MB):", round(PRETRAIN_CKPT.stat().st_size / 1024**2, 2))

EXP_DRIVE_DIR = PATHS["checkpoints_dir"] / MODEL_KEY
EXP_DRIVE_DIR.mkdir(parents=True, exist_ok=True)
BASELINE_CACHE = EXP_DRIVE_DIR / f"{MODEL_KEY}_baseline_metrics_ultralytics_{ultralytics.__version__}.json"

from copy import deepcopy
from ultralytics.models.yolo.detect.train import DetectionTrainer

base_model = YOLO(str(PRETRAIN_CKPT))
if len(base_model.names) != 14 or base_model.model.model[-1].nc != 14:
    raise RuntimeError("Expected the original UVH-26-MV YOLO11-S checkpoint with 14 classes.")

# Use the actual Ultralytics trainer model factory without starting training.
head_probe = DetectionTrainer.__new__(DetectionTrainer)
head_probe.data = {"nc": 4, "channels": 3}
probe_model = head_probe.get_model(cfg=deepcopy(base_model.model.yaml), weights=base_model.model, verbose=False)
backbone_key = "model.0.conv.weight"
if probe_model.model[-1].nc != 4 or not torch.equal(
    base_model.model.state_dict()[backbone_key], probe_model.state_dict()[backbone_key]
):
    raise RuntimeError("YOLO11-S 14-to-4 class model or backbone weight transfer failed.")
bn_limit = torch.finfo(torch.float16).max
source_bn = {name: value for name, value in base_model.model.named_buffers() if name.endswith("running_var")}
if not source_bn:
    raise RuntimeError("No BN running variances in the verified MV source checkpoint.")
source_bad_bn = [name for name, value in source_bn.items() if not torch.isfinite(value).all().item()]
print(f"MV source BN: {len(source_bad_bn)}/{len(source_bn)} buffers contain non-finite values; "
      f"finite buffers above FP16 max: {sum(bool(((value > bn_limit) & torch.isfinite(value)).any()) for value in source_bn.values())}.")
print("MV source non-finite BN buffers:", source_bad_bn)
print("YOLO11 checkpoint compatibility PASS: 14 classes loaded, 4-class head and backbone transfer verified.")
del probe_model, head_probe

ready_val_imgs, _ = stu.load_csv_split(PATHS["csv_dir"], "val")

if BASELINE_CACHE.exists():
    print("Tìm thấy kết quả Baseline đã lưu trên Drive, nạp lại để tiết kiệm thời gian:")
    baseline_metrics = json.loads(BASELINE_CACHE.read_text(encoding="utf-8"))
else:
    print("Số lớp trong checkpoint gốc:", len(base_model.names), base_model.names)

    raw_preds = []
    device_arg = 0
    for idx, row in enumerate(ready_val_imgs):
        iid = int(row["image_id"])
        img_p = row["image_path"]
        res = base_model.predict(
            source=img_p,
            imgsz=IMGSZ,
            conf=stu.COCO_SCORE_THRESHOLD,
            iou=0.70,
            device=device_arg,
            verbose=False,
        )[0]
        if res.boxes is not None and len(res.boxes) > 0:
            xyxys = res.boxes.xyxy.detach().cpu().tolist()
            confs = res.boxes.conf.detach().cpu().tolist()
            clss = res.boxes.cls.detach().cpu().tolist()
            for box, sc, cid in zip(xyxys, confs, clss):
                raw_preds.append({
                    "image_id": iid,
                    "class_id": int(cid),
                    "score": float(sc),
                    "bbox_xyxy": box,
                })
        if (idx + 1) % 150 == 0 or (idx + 1) == len(ready_val_imgs):
            print(f"  [Baseline YOLO11-S] Đã suy luận {idx+1}/{len(ready_val_imgs)} ảnh val", flush=True)

    mapped_preds = stu.remap_and_clean_predictions(
        raw_preds,
        class_map=stu.UVH14_ZERO_INDEXED_TO_TARGET4,
        apply_merged_nms=True,
    )
    baseline_metrics = stu.evaluate_predictions_common(PATHS["csv_dir"], mapped_preds, split="val")
    BASELINE_CACHE.write_text(json.dumps(baseline_metrics, indent=2, ensure_ascii=False), encoding="utf-8")

print(f"Baseline YOLO11-S | mAP@50:95 = {baseline_metrics['map50_95']:.4f} | mAP@50 = {baseline_metrics['map50']:.4f} | MAE = {baseline_metrics['mae_total']:.3f}")

# %% Colab cell 13
import csv
import io
import math
import tempfile
from copy import deepcopy
from datetime import datetime, timezone
from types import SimpleNamespace

RUN_NAME = "yolo11s_uvh26_4cls_fp32_v2"
RUN_DIR = EXP_DRIVE_DIR / RUN_NAME
LAST_PT = RUN_DIR / "weights" / "last.pt"
BEST_PT = RUN_DIR / "weights" / "best.pt"
TIMER_FILE = RUN_DIR / "train_timer.json"
RESULTS_CSV = RUN_DIR / "results.csv"
LOSS_COLUMNS = [f"{split}/{name}_loss" for split in ("train", "val") for name in ("box", "cls", "dfl")]
CHECKPOINT_FORMAT = "smart_traffic_fp32_ema_v2"
PROVENANCE = {
    "run_id": RUN_NAME,
    "ultralytics_version": ultralytics.__version__,
    "base_checkpoint_sha256": stu.CHECKPOINT_SPECS[MODEL_KEY]["sha256"],
    "dataset_revision": stu.DATASET_REV,
    "manifest_sha256": {
        split: stu.sha256_file(PATHS["manifests_dir"] / f"uvh26_mv_{split}_selection_n{count}_s42.json")
        for split, count in (("train", 3000), ("val", 600))
    },
    "seed": SEED,
    "epochs": EPOCHS,
    "imgsz": IMGSZ,
    "batch": BATCH_SIZE,
    "amp": False,
    "bn_init": "train_only_bn_activation_moments_v1",
}

def require_finite_losses(values, stage):
    if not torch.isfinite(values).all().item():
        raise FloatingPointError(f"{stage}: non-finite YOLO losses {values.detach().cpu().tolist()}. Stop and preserve {RUN_DIR}.")


def check_train_batch(trainer):
    require_finite_losses(trainer.loss_items, f"Training epoch {trainer.epoch + 1}")


def check_val_batch(validator):
    if validator.training:
        require_finite_losses(validator.loss, f"Validation batch {validator.batch_i + 1}")


METRIC_COLUMNS = ("metrics/precision(B)", "metrics/recall(B)", "metrics/mAP50(B)", "metrics/mAP50-95(B)")


def checked_epoch_rows():
    with RESULTS_CSV.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream, skipinitialspace=True)
        reader.fieldnames = [name.strip() for name in (reader.fieldnames or [])]
        if not {"epoch", "time", *LOSS_COLUMNS, *METRIC_COLUMNS}.issubset(reader.fieldnames):
            raise RuntimeError(f"Missing required columns in {RESULTS_CSV}")
        rows = []
        for epoch, raw_row in enumerate(reader, 1):
            row = {name: float(value) for name, value in raw_row.items()}
            if row["epoch"] != epoch or not all(math.isfinite(value) for value in row.values()):
                raise RuntimeError(f"Invalid or non-finite epoch {epoch} in {RESULTS_CSV}.")
            rows.append(row)
    return rows


def checked_epoch_count():
    return len(checked_epoch_rows())



def require_fp32_model(model, label):
    if not isinstance(model, torch.nn.Module):
        raise RuntimeError(f"{label}: missing serialized model")
    buffers = dict(model.named_buffers())
    tensors = {**buffers, **model.state_dict()}
    for name, tensor in tensors.items():
        if not tensor.is_floating_point():
            continue
        kind = "buffer" if name in buffers else "parameter"
        if tensor.dtype != torch.float32:
            raise RuntimeError(f"{label}: {kind} {name} has dtype {tensor.dtype}; expected FP32")
        if not torch.isfinite(tensor).all().item():
            bad = ~torch.isfinite(tensor)
            index = tuple(bad.nonzero(as_tuple=False)[0].tolist())
            raise FloatingPointError(f"{label}: {kind} {name} dtype={tensor.dtype}, first non-finite index={index}, value={tensor[index].item()}")
    return model


def checkpoint_model(ckpt):
    return ckpt.get("ema") if ckpt.get("ema") is not None else ckpt.get("model")


def fp32_optimizer_cpu(optimizer):
    def snapshot(value):
        if isinstance(value, torch.Tensor):
            if value.is_floating_point() and (value.dtype != torch.float32 or not torch.isfinite(value).all().item()):
                raise FloatingPointError("Expected finite FP32 optimizer tensors before checkpoint save.")
            return value.detach().to(device="cpu", copy=True)
        if isinstance(value, dict):
            return {key: snapshot(item) for key, item in value.items()}
        if isinstance(value, list):
            return [snapshot(item) for item in value]
        if isinstance(value, tuple):
            return tuple(snapshot(item) for item in value)
        return value
    return snapshot(optimizer.state_dict())


def load_verified_fp32(path, provenance, *, epoch=None, require_optimizer=False):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if (ckpt.get("checkpoint_format") != CHECKPOINT_FORMAT or ckpt.get("provenance") != provenance
            or ckpt.get("version") != "8.3.120" or ckpt.get("train_args", {}).get("amp") is not False):
        raise RuntimeError(f"{path.name}: checkpoint format, version or provenance mismatch")
    report = ckpt.get("bn_initialization", {})
    valid_estimates = report.get("method") == provenance["bn_init"] and report.get("images") == 3000 and bool(report.get("modules"))
    valid_unchanged = (report.get("method") == "no_invalid_bn_buffers" and report.get("images") == 0
                       and report.get("modules") == [])
    if not (valid_estimates or valid_unchanged):
        raise RuntimeError(f"{path.name}: missing or inconsistent BN initialization provenance")
    if epoch is not None and ckpt.get("epoch") != epoch:
        raise RuntimeError(f"{path.name}: expected checkpoint epoch index {epoch}; got {ckpt.get('epoch')}")
    require_fp32_model(checkpoint_model(ckpt), path.name)
    if require_optimizer:
        optimizer = ckpt.get("optimizer")
        if not isinstance(optimizer, dict) or "state" not in optimizer:
            raise RuntimeError(f"{path.name}: missing optimizer state")
        for state in optimizer["state"].values():
            for value in state.values():
                if torch.is_tensor(value) and value.is_floating_point() and (
                    value.dtype != torch.float32 or not torch.isfinite(value).all().item()
                ):
                    raise FloatingPointError(f"{path.name}: non-finite or reduced-precision optimizer state")
    return ckpt


def write_checkpoint_bytes(path, data):
    part = path.with_suffix(path.suffix + ".part")
    try:
        part.write_bytes(data)
        part.replace(path)
    finally:
        part.unlink(missing_ok=True)


def serialized_checkpoint(payload):
    buffer = io.BytesIO()
    torch.save(payload, buffer)
    return buffer.getvalue()


def affected_batchnorms(model):
    bn = {}
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.modules.batchnorm._BatchNorm) and module.running_var is not None:
            if not (torch.isfinite(module.running_var).all() and torch.isfinite(module.running_mean).all()):
                bn[name] = module
    return bn


def reestimate_bn_statistics(model, batches, expected_images):
    affected = affected_batchnorms(model)
    if not affected:
        return {"modules": [], "images": 0, "method": "no_invalid_bn_buffers"}
    repairable = {".".join(filter(None, (name, buffer))) for name in affected for buffer in ("running_mean", "running_var")}
    for name, value in model.state_dict().items():
        if name not in repairable and value.is_floating_point() and not torch.isfinite(value).all().item():
            raise FloatingPointError(f"BN estimation cannot repair non-finite model tensor {name}.")

    moments = {}
    modes = {m: m.training for m in model.modules()}
    tracking = {m: m.track_running_stats for m in affected.values()}
    handles = []
    images_seen = 0

    def capture(name):
        def observe(module, args):
            x = args[0].detach()
            axes = (0, *range(2, x.ndim))
            var, mean = torch.var_mean(x, dim=axes, correction=0)
            var, mean = var.to("cpu", dtype=torch.float64), mean.to("cpu", dtype=torch.float64)
            count = x.numel() // x.shape[1]
            prior_count, prior_mean, m2, calls = moments.get(name, (0, torch.zeros_like(mean), torch.zeros_like(var), 0))
            total = prior_count + count
            delta = mean - prior_mean
            moments[name] = (total, prior_mean + delta * (count / total),
                             m2 + var * count + delta.square() * (prior_count * count / total), calls + 1)
        return observe

    try:
        model.eval()
        for name, module in affected.items():
            # Use true batch statistics for these forwards. Leave the original buffers untouched until estimates are ready.
            module.train(True)
            module.track_running_stats = False
            handles.append(module.register_forward_pre_hook(capture(name)))
        with torch.no_grad():
            for images in batches:
                model(images)
                images_seen += images.shape[0]
                if images_seen % 400 == 0 or images_seen == expected_images:
                    print(f"[Train-only BN] {images_seen}/{expected_images} train images", flush=True)
    finally:
        for handle in handles:
            handle.remove()
        for module, mode in modes.items():
            module.training = mode
        for module, flag in tracking.items():
            module.track_running_stats = flag

    if images_seen != expected_images or moments.keys() != affected.keys():
        raise RuntimeError("Incomplete train-only BN estimation; no statistics were assigned.")
    estimates = {}
    for name, module in affected.items():
        count, mean, m2, calls = moments[name]
        if count <= 1:
            raise RuntimeError(f"Insufficient observations for BN {name}.")
        mean = mean.to(module.running_mean)
        variance = (m2 / (count - 1)).to(module.running_var)
        if not (torch.isfinite(mean).all() and torch.isfinite(variance).all() and (variance >= 0).all()):
            raise FloatingPointError(f"Non-finite or negative train-only estimate for BN {name}.")
        estimates[name] = (mean, variance, calls)
    with torch.no_grad():
        for name, (mean, variance, calls) in estimates.items():
            module = affected[name]
            module.running_mean.copy_(mean)
            module.running_var.copy_(variance)
            module.num_batches_tracked.fill_(calls)
    return {"modules": list(estimates), "images": images_seen, "method": PROVENANCE["bn_init"]}


def train_only_bn_batches(rows, device):
    import cv2
    import numpy as np
    from ultralytics.data.augment import LetterBox

    letterbox = LetterBox(new_shape=(IMGSZ, IMGSZ), auto=False)
    for start in range(0, len(rows), BATCH_SIZE):
        batch = []
        for row in rows[start:start + BATCH_SIZE]:
            image = cv2.imread(row["image_path"])
            if image is None:
                raise RuntimeError(f"Cannot read train image_id={row['image_id']} for BN estimation")
            batch.append(letterbox(image=image)[:, :, ::-1])
        images = np.ascontiguousarray(np.stack(batch).transpose(0, 3, 1, 2))
        yield torch.from_numpy(images).to(device=device, dtype=torch.float32).div_(255.0)


def prepare_fp32_training(trainer):
    if bool(trainer.amp) or trainer.args.amp is not False:
        raise RuntimeError("FP32 v2 requires AMP off before the first training batch.")
    if trainer.start_epoch == 0:
        rows, _ = stu.load_csv_split(PATHS["csv_dir"], "train")
        manifest = PATHS["manifests_dir"] / "uvh26_mv_train_selection_n3000_s42.json"
        selection = json.loads(manifest.read_text(encoding="utf-8"))
        ids = {int(item["id"]) for item in selection["images"]}
        if len(rows) != 3000 or len(ids) != 3000 or {int(row["image_id"]) for row in rows} != ids:
            raise RuntimeError("BN estimation requires the exact 3000 unique manifest train images.")
        report = reestimate_bn_statistics(trainer.model, train_only_bn_batches(rows, trainer.device), len(rows))
        ema_modules = dict(trainer.ema.ema.named_modules())
        train_modules = dict(trainer.model.named_modules())
        with torch.no_grad():
            for name in report["modules"]:
                for key in ("running_mean", "running_var", "num_batches_tracked"):
                    getattr(ema_modules[name], key).copy_(getattr(train_modules[name], key))
        trainer.bn_initialization = report
    else:
        trainer.bn_initialization = load_verified_fp32(LAST_PT, PROVENANCE, require_optimizer=True)["bn_initialization"]
    require_fp32_model(trainer.model, "training model")
    require_fp32_model(trainer.ema.ema, "training EMA")
    print("[FP32 BN provenance] " + json.dumps(trainer.bn_initialization), flush=True)


class FP32DetectionTrainer(DetectionTrainer):
    checkpoint_provenance = PROVENANCE

    def optimizer_step(self):
        # Match Ultralytics 8.3.120 ordering and clipping threshold, but fail before updating invalid gradients.
        self.scaler.unscale_(self.optimizer)
        try:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=10.0, error_if_nonfinite=True)
        except RuntimeError as exc:
            raise RuntimeError(f"YOLO gradient check failed in epoch {self.epoch + 1}. Preserve {RUN_DIR}.") from exc
        self.scaler.step(self.optimizer)
        self.scaler.update()
        self.optimizer.zero_grad()
        if self.ema:
            self.ema.update(self.model)

    def save_model(self):
        if bool(self.amp) or self.args.amp is not False:
            raise RuntimeError("Refusing to save v2 with AMP enabled.")
        ema = require_fp32_model(deepcopy(self.ema.ema).cpu(), "EMA before save")
        if hasattr(ema, "criterion"):
            ema.criterion = None
        # Same schema and selection as 8.3.120. Keep EMA and AdamW state at their original dtype.
        payload = {
            "epoch": self.epoch, "best_fitness": self.best_fitness, "model": None, "ema": ema,
            "updates": self.ema.updates, "optimizer": fp32_optimizer_cpu(self.optimizer),
            "train_args": vars(self.args).copy(), "train_metrics": {**self.metrics, "fitness": self.fitness},
            "train_results": self.read_results_csv(), "date": datetime.now(timezone.utc).isoformat(),
            "version": ultralytics.__version__, "checkpoint_format": CHECKPOINT_FORMAT,
            "provenance": self.checkpoint_provenance, "bn_initialization": self.bn_initialization,
        }
        targets = [self.last]
        if self.best_fitness == self.fitness:
            targets.append(self.best)
        if self.save_period > 0 and self.epoch % self.save_period == 0:
            targets.append(self.wdir / f"epoch{self.epoch}.pt")
        data = serialized_checkpoint(payload)
        for path in targets:
            write_checkpoint_bytes(path, data)
        if self.epoch == 0:
            scope = getattr(self, "checkpoint_audit_label", "FP32 epoch 1")
            for path in targets:
                load_verified_fp32(path, self.checkpoint_provenance, epoch=0, require_optimizer=True)
                print(f"[{scope}] verified {path.name}, sha256={stu.sha256_file(path)}", flush=True)

    def final_eval(self):
        # Bypass the pinned final_eval -> strip_optimizer FP16 conversion only for this trainer.
        for path in (self.last, self.best):
            load_verified_fp32(path, self.checkpoint_provenance, require_optimizer=True)
        self.validator.args.plots = self.args.plots
        self.validator.args.half = False
        self.metrics = self.validator(model=self.best)
        self.metrics.pop("fitness", None)
        self.run_callbacks("on_fit_epoch_end")


def run_fp32_checkpoint_preflight():
    with tempfile.TemporaryDirectory(prefix="yolo_fp32_preflight_") as directory:
        trainer = FP32DetectionTrainer.__new__(FP32DetectionTrainer)
        trainer.wdir = Path(directory)
        trainer.checkpoint_audit_label = "FP32 CPU fixture"
        trainer.last, trainer.best = (trainer.wdir / name for name in ("last.pt", "best.pt"))
        trainer.args = SimpleNamespace(amp=False, plots=False)
        trainer.amp = False
        trainer.epoch, trainer.save_period, trainer.best_fitness, trainer.fitness = 0, 1, 0.5, 0.5
        trainer.metrics = {}
        trainer.bn_initialization = {"modules": [], "images": 0, "method": "no_invalid_bn_buffers"}
        trainer.read_results_csv = lambda: {}
        bn = torch.nn.BatchNorm1d(2)
        bn.running_var[0] = 70000.0
        trainer.ema = SimpleNamespace(ema=bn, updates=1)
        trainer.optimizer = SimpleNamespace(state_dict=lambda: {"state": {0: {"exp_avg_sq": torch.tensor([70000.0])}}, "param_groups": []})
        trainer.save_model()
        paths = (trainer.last, trainer.best, trainer.wdir / "epoch0.pt")
        hashes = {path: stu.sha256_file(path) for path in paths}
        for path in paths:
            loaded = load_verified_fp32(path, PROVENANCE, epoch=0, require_optimizer=True)
            assert loaded["ema"].running_var.tolist() == [70000.0, 1.0]
            assert loaded["ema"].num_batches_tracked.dtype == torch.int64
            assert loaded["optimizer"]["state"][0]["exp_avg_sq"].item() == 70000.0

        class ValidationProbe:
            args = SimpleNamespace(half=True)

            def __call__(self, *, model):
                assert model == trainer.best and self.args.half is False
                assert load_verified_fp32(model, PROVENANCE)["ema"].running_var[0].item() == 70000.0
                return {"fitness": 0.5}

        trainer.validator = ValidationProbe()
        callbacks = []
        trainer.run_callbacks = callbacks.append
        trainer.final_eval()
        assert callbacks == ["on_fit_epoch_end"]
        assert all(stu.sha256_file(path) == hashes[path] for path in paths)
    print("[FP32 preflight PASS] CPU best/last/epoch0 roundtrip and final_eval preserved BN variance 70000 and optimizer FP32.", flush=True)



def report_path_guard():
    for suffix in ("result.json", "summary.csv", "history.csv"):
        existing = PATHS["results_dir"] / f"{MODEL_KEY}_{suffix}"
        if existing.exists():
            raise FileExistsError(f"Preserving existing result: {existing}. Archive it before publishing v2.")


def inference_copy(best, output):
    source = load_verified_fp32(best, PROVENANCE, require_optimizer=True)
    source_sha = stu.sha256_file(best)
    model = checkpoint_model(source)
    if not output.exists():
        payload = {**source, "model": model, "ema": None, "optimizer": None, "source_sha256": source_sha}
        write_checkpoint_bytes(output, serialized_checkpoint(payload))
    saved = load_verified_fp32(output, PROVENANCE, epoch=source["epoch"])
    source_sd, output_sd = model.state_dict(), checkpoint_model(saved).state_dict()
    if (saved.get("source_sha256") != source_sha or saved.get("optimizer") is not None
            or source_sd.keys() != output_sd.keys()
            or any(not torch.equal(tensor, output_sd[key]) for key, tensor in source_sd.items())):
        raise RuntimeError(f"{output.name}: inference copy does not match best.pt exactly.")
    return source["epoch"] + 1, source_sha


run_fp32_checkpoint_preflight()
if not TRAIN_FP32_V2:
    raise RuntimeError("FP32 preflight finished. TRAIN_FP32_V2 is False; enable it only after retrain approval.")
if ultralytics.__version__ != "8.3.120" or "T4" not in ENV_INFO["gpu_name"].split():
    raise RuntimeError("FP32 v2 requires Ultralytics 8.3.120 on a T4 GPU.")
if tuple(DATASET_SUMMARY["splits"][split]["ready_images"] for split in ("train", "val")) != (3000, 600):
    raise RuntimeError("FP32 v2 requires the original 3000/600 dataset.")
report_path_guard()
phys_batch = BATCH_SIZE
device_arg = 0
prev_elapsed = float(json.loads(TIMER_FILE.read_text(encoding="utf-8"))["elapsed_sec"]) if TIMER_FILE.is_file() else 0.0
need_train = True
resume_mode = False
if LAST_PT.is_file():
    ckpt = load_verified_fp32(LAST_PT, PROVENANCE, require_optimizer=True)
    completed = checked_epoch_count()
    if completed != ckpt["epoch"] + 1 or completed > EPOCHS:
        raise RuntimeError(f"Checkpoint and results.csv disagree in {RUN_DIR}. Preserve this run.")
    need_train = completed < EPOCHS
    resume_mode = need_train
    del ckpt
elif RUN_DIR.exists() and any(RUN_DIR.iterdir()):
    raise RuntimeError(f"No valid last.pt in {RUN_DIR}. Preserve this run directory.")

if need_train:
    ft_model = YOLO(str(LAST_PT if resume_mode else PRETRAIN_CKPT))
    ft_model.add_callback("on_train_start", prepare_fp32_training)
    ft_model.add_callback("on_train_batch_end", check_train_batch)
    ft_model.add_callback("on_val_batch_end", check_val_batch)
    t0 = time.time()
    if resume_mode:
        ft_model.train(trainer=FP32DetectionTrainer, resume=True, device=device_arg, data=str(DATA_YAML_PATH))
    else:
        ft_model.train(
            trainer=FP32DetectionTrainer,
            amp=False,
            half=False,
            data=str(DATA_YAML_PATH),
            epochs=EPOCHS,
            imgsz=IMGSZ,
            batch=phys_batch,
            nbs=64,
            optimizer="AdamW",
            lr0=0.001,
            lrf=0.01,
            weight_decay=0.0005,
            cos_lr=True,
            warmup_epochs=3.0,
            mosaic=1.0,
            close_mosaic=10,
            fliplr=0.5,
            hsv_h=0.015,
            hsv_s=0.7,
            hsv_v=0.4,
            seed=SEED,
            deterministic=True,
            device=device_arg,
            workers=4,
            project=str(EXP_DRIVE_DIR),
            name=RUN_NAME,
            exist_ok=True,
            save=True,
            save_period=1,
            plots=True,
        )

    elapsed = prev_elapsed + time.time() - t0
    TIMER_FILE.write_text(json.dumps({"elapsed_sec": elapsed}, indent=2), encoding="utf-8")
rows = checked_epoch_rows()
if len(rows) != EPOCHS:
    raise RuntimeError(f"Expected {EPOCHS} finite epochs in {RESULTS_CSV}; evaluation skipped.")
load_verified_fp32(LAST_PT, PROVENANCE, epoch=EPOCHS - 1, require_optimizer=True)
total_train_sec = float(json.loads(TIMER_FILE.read_text(encoding="utf-8"))["elapsed_sec"]) if TIMER_FILE.is_file() else rows[-1]["time"]
if not math.isfinite(total_train_sec) or total_train_sec <= 0:
    raise RuntimeError("Missing valid training duration for FP32 v2.")
EVAL_PT = BEST_PT.with_name("best_fp32_inference.pt")
source_epoch, source_sha = inference_copy(BEST_PT, EVAL_PT)
CHECKPOINT_PROVENANCE = {
    **PROVENANCE, "storage_format": CHECKPOINT_FORMAT, "source_path": str(BEST_PT),
    "source_epoch": source_epoch, "source_sha256": source_sha,
    "bn_initialization": load_verified_fp32(EVAL_PT, PROVENANCE)["bn_initialization"],
    "evaluated_sha256": stu.sha256_file(EVAL_PT), "results_csv_sha256": stu.sha256_file(RESULTS_CSV),
}
print(json.dumps(CHECKPOINT_PROVENANCE, indent=2), flush=True)


# %% Colab cell 15
report_path_guard()
assert EVAL_PT.exists(), f"Không tìm thấy {EVAL_PT}!"
best_model = YOLO(str(EVAL_PT))
device_arg = 0

ft_raw_preds = []
for idx, row in enumerate(ready_val_imgs):
    iid = int(row["image_id"])
    res = best_model.predict(
        source=row["image_path"],
        imgsz=IMGSZ,
        conf=stu.COCO_SCORE_THRESHOLD,
        iou=0.70,
        device=device_arg,
        verbose=False,
    )[0]
    if res.boxes is not None and len(res.boxes) > 0:
        for box, sc, cid in zip(
            res.boxes.xyxy.detach().cpu().tolist(),
            res.boxes.conf.detach().cpu().tolist(),
            res.boxes.cls.detach().cpu().tolist(),
        ):
            ft_raw_preds.append({
                "image_id": iid,
                "class_id": int(cid),
                "score": float(sc),
                "bbox_xyxy": box,
            })
    if (idx + 1) % 150 == 0 or (idx + 1) == len(ready_val_imgs):
        print(f"  [Fine-tuned YOLO11-S] Đã suy luận {idx+1}/{len(ready_val_imgs)} ảnh val", flush=True)

ft_preds = stu.remap_and_clean_predictions(ft_raw_preds, class_map=None, apply_merged_nms=False)
finetuned_metrics = stu.evaluate_predictions_common(PATHS["csv_dir"], ft_preds, split="val")

# Đo Latency & FPS thực tế (batch=1, 640x640, warm-up 20, đo 200 ảnh)
val_img_paths = [Path(r["image_path"]) for r in ready_val_imgs]
latency_metrics = stu.benchmark_latency(
    infer_one_fn=lambda p: best_model.predict(source=str(p), imgsz=IMGSZ, conf=stu.OP_CONF_THRESHOLD, device=device_arg, verbose=False),
    image_paths=val_img_paths,
    warmup=20,
    measure=200,
)

# Đọc Learning Curves từ results.csv của Ultralytics
learning_history = []
results_csv = RUN_DIR / "results.csv"
if results_csv.exists():
    df_hist = pd.read_csv(results_csv)
    df_hist.columns = [c.strip() for c in df_hist.columns]
    for _, r in df_hist.iterrows():
        train_loss = float(r.get("train/box_loss", 0.0)) + float(r.get("train/cls_loss", 0.0)) + float(r.get("train/dfl_loss", 0.0))
        learning_history.append({
            "epoch": int(r["epoch"]),
            "train_loss": round(train_loss, 5),
            "val_map50_95": round(float(r.get("metrics/mAP50-95(B)", 0.0)), 5),
            "val_map50": round(float(r.get("metrics/mAP50(B)", 0.0)), 5),
            "lr": float(r.get("lr/pg0", 0.0)),
            "epoch_time_sec": round(float(r.get("time", 0.0)), 2),
        })

train_config_record = {
    "arch": f"YOLO11-S (Ultralytics {ultralytics.__version__})",
    "run_id": RUN_NAME,
    "amp": False,
    "checkpoint_dtype": "float32",
    "checkpoint_provenance": CHECKPOINT_PROVENANCE,
    "seed": SEED,
    "imgsz": IMGSZ,
    "epochs": EPOCHS,
    "physical_batch_size": phys_batch,
    "nominal_batch_size_nbs": 64,
    "effective_batch_size": phys_batch,
    "optimizer": "AdamW (lr0=1e-3, cos_lr=True, wd=5e-4)",
    "augmentation": "Mosaic=1.0 (close_mosaic=10), FlipLR=0.5, HSV=(0.015,0.7,0.4)",
    "train_images": DATASET_SUMMARY["splits"]["train"]["ready_images"],
    "val_images": DATASET_SUMMARY["splits"]["val"]["ready_images"],
}

saved_files = stu.save_standardized_model_results(
    results_dir=PATHS["results_dir"],
    model_key=MODEL_KEY,
    env_info=ENV_INFO,
    train_config=train_config_record,
    baseline_metrics=baseline_metrics,
    finetuned_metrics=finetuned_metrics,
    latency_metrics=latency_metrics,
    checkpoint_path=EVAL_PT,
    training_time_sec=total_train_sec,
    learning_history=learning_history,
    notes="The baseline uses the original UVH-26-MV checkpoint as supplied, with 20 BN running_var buffers containing Inf, evaluated with the 14-to-4 mapping and class-wise NMS. FP32 v2 recalibrates the affected BN statistics using only the 3000 training images before fine-tuning. The comparison therefore measures their combined effect. It does not isolate the gain from fine-tuning alone. Model size is the optimizer-free FP32 inference artifact.",
)

print("\n=== TÓM TẮT KẾT QUẢ YOLO11-S ===")
print(pd.read_csv(saved_files["summary_csv"]).T)

# %% Colab cell 17
import seaborn as sns
import numpy as np

fig_dir = PATHS["results_dir"] / f"figures_{MODEL_KEY}_fp32_v2"
fig_dir.mkdir(parents=True, exist_ok=True)

if learning_history:
    df_h = pd.DataFrame(learning_history)
    fig, ax1 = plt.subplots(1, 2, figsize=(13, 4.5))
    ax1[0].plot(df_h["epoch"], df_h["train_loss"], marker="o", color="#1f77b4")
    ax1[0].set_title("YOLO11-S — Train Loss theo Epoch")
    ax1[0].set_xlabel("Epoch")
    ax1[0].set_ylabel("Loss (box + cls + dfl)")
    ax1[0].grid(True, alpha=0.3)

    ax1[1].plot(df_h["epoch"], df_h["val_map50_95"], marker="o", label="Val mAP@50:95", color="#2ca02c")
    ax1[1].plot(df_h["epoch"], df_h["val_map50"], marker="s", label="Val mAP@50", color="#ff7f0e")
    ax1[1].axhline(baseline_metrics["map50_95"], linestyle="--", color="gray", label="Baseline mAP@50:95")
    ax1[1].set_title("YOLO11-S — Validation mAP theo Epoch")
    ax1[1].set_xlabel("Epoch")
    ax1[1].set_ylabel("mAP")
    ax1[1].legend()
    ax1[1].grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(fig_dir / "learning_curves.png", dpi=180)
    plt.show()

cm = np.array(finetuned_metrics["confusion_matrix"]["matrix"])
labels = finetuned_metrics["confusion_matrix"]["labels"]
plt.figure(figsize=(6.5, 5.5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels)
plt.title("YOLO11-S — Confusion Matrix (Val, conf=0.25, IoU=0.50)")
plt.xlabel("Predicted")
plt.ylabel("Ground Truth")
plt.tight_layout()
plt.savefig(fig_dir / "confusion_matrix.png", dpi=180)
plt.show()
