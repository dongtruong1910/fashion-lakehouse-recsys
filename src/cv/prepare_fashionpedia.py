"""TASK-CV-04A: Convert Fashionpedia Parquet (46 classes, Pascal VOC xyxy) to 12-Class YOLO Format."""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import io
import json
from pathlib import Path
import sys
from typing import Any, Sequence

from PIL import Image
import pyarrow.parquet as pq
import yaml

repo_root = Path(__file__).resolve().parent.parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from src.utils.config import get_class_mapping_config, get_model_config, get_paths_config
from src.utils.seed import seed_everything


def load_fashionpedia_category_names(dataset_infos_path: Path) -> list[str]:
    """Load the ordered list of 46 Fashionpedia category names from `dataset_infos.json`."""
    data = json.loads(Path(dataset_infos_path).read_text(encoding="utf-8"))
    if "detection-datasets--fashionpedia" in data:
        info = data["detection-datasets--fashionpedia"]
    else:
        info = next(iter(data.values()))
    names = info["features"]["objects"]["feature"]["category"]["names"]
    return [str(n) for n in names]


def build_fp_id_to_detector_id_map(
    fp_names: Sequence[str],
    class_cfg: dict[str, Any],
) -> dict[int, int]:
    """Map Fashionpedia category IDs (`0..45`) to canonical 12-class detector IDs (`0..11`)."""
    det_classes = {int(k): str(v) for k, v in class_cfg["detector_classes"].items()}
    det_name_to_id = {name: cid for cid, name in det_classes.items()}
    fp_to_det_name = {str(k): str(v) for k, v in class_cfg["fashionpedia_to_detector"].items()}

    mapping: dict[int, int] = {}
    for fp_id, fp_name in enumerate(fp_names):
        det_name = fp_to_det_name.get(str(fp_name))
        if det_name is not None:
            if det_name not in det_name_to_id:
                raise ValueError(
                    f"fashionpedia_to_detector maps '{fp_name}' -> '{det_name}', "
                    f"which is not in detector_classes {sorted(det_name_to_id)}."
                )
            mapping[int(fp_id)] = int(det_name_to_id[det_name])
    return mapping


def xyxy_to_yolo_norm(
    bbox_xyxy: Sequence[float],
    img_w: int,
    img_h: int,
) -> tuple[float, float, float, float] | None:
    """Convert Pascal VOC `[x1, y1, x2, y2]` pixel box to normalized YOLO `(cx, cy, bw, bh)`.

    Clamps coordinates to `[0, img_w]` / `[0, img_h]` and returns `None` for degenerate boxes
    (`(x2 - x1) <= 1.0` or `(y2 - y1) <= 1.0` or non-finite values).
    """
    if img_w <= 0 or img_h <= 0 or len(bbox_xyxy) != 4:
        return None
    try:
        x1, y1, x2, y2 = (float(bbox_xyxy[0]), float(bbox_xyxy[1]), float(bbox_xyxy[2]), float(bbox_xyxy[3]))
    except (TypeError, ValueError):
        return None

    import math

    if not all(math.isfinite(v) for v in (x1, y1, x2, y2)):
        return None

    x1_c = max(0.0, min(float(img_w), x1))
    y1_c = max(0.0, min(float(img_h), y1))
    x2_c = max(0.0, min(float(img_w), x2))
    y2_c = max(0.0, min(float(img_h), y2))

    bw_px = x2_c - x1_c
    bh_px = y2_c - y1_c
    if bw_px <= 1.0 or bh_px <= 1.0:
        return None

    cx = ((x1_c + x2_c) / 2.0) / float(img_w)
    cy = ((y1_c + y2_c) / 2.0) / float(img_h)
    bw = bw_px / float(img_w)
    bh = bh_px / float(img_h)

    cx = max(0.0, min(1.0, cx))
    cy = max(0.0, min(1.0, cy))
    bw = max(0.0, min(1.0, bw))
    bh = max(0.0, min(1.0, bh))
    if bw <= 0.0 or bh <= 0.0:
        return None
    return (cx, cy, bw, bh)


def resolve_fashionpedia_output_dir(
    paths: dict[str, Any],
    smoke_test: bool = False,
    output_override: str | None = None,
) -> Path:
    """Resolve output directory for Fashionpedia YOLO export with strict smoke isolation (A03)."""
    splits_root = Path(paths["splits"]["hm_product_split"]).parent
    prod_out = splits_root / "fashionpedia_yolo_val"
    smoke_base = Path(paths["lakehouse"].get("smoke_base_dir", "data/lakehouse_smoke"))
    smoke_out = smoke_base / "fashionpedia_yolo_smoke"

    if not smoke_test:
        return Path(output_override) if output_override else prod_out

    out_dir = Path(output_override) if output_override else smoke_out
    resolved_out = out_dir.resolve()
    resolved_splits = splits_root.resolve()
    if resolved_out == resolved_splits or resolved_splits in resolved_out.parents:
        raise ValueError(
            f"Safety violation (A03): smoke run cannot write inside '{splits_root}' (got '{out_dir}')."
        )
    return out_dir


def resolve_fashionpedia_summary_path(
    paths: dict[str, Any],
    smoke_test: bool = False,
    smoke_out_dir: Path | None = None,
) -> Path:
    """Resolve JSON summary path for Fashionpedia 12-class conversion."""
    prod_summary = Path(paths["reports"]["tables_dir"]) / "fashionpedia_12class_summary.json"
    if not smoke_test:
        return prod_summary
    base_dir = smoke_out_dir or (
        Path(paths["lakehouse"].get("smoke_base_dir", "data/lakehouse_smoke"))
        / "fashionpedia_yolo_smoke"
    )
    return base_dir / "fashionpedia_12class_summary_smoke.json"


def _write_rgb_jpeg_and_size(img_bytes: bytes, dest_path: Path) -> tuple[int, int]:
    """Ensure RGB JPEG output on disk and return actual `(width, height)`."""
    with Image.open(io.BytesIO(img_bytes)) as im:
        actual_w, actual_h = im.size
        if im.format == "JPEG" and im.mode == "RGB":
            dest_path.write_bytes(img_bytes)
        else:
            im.convert("RGB").save(dest_path, format="JPEG", quality=95)
    return actual_w, actual_h


def prepare_fashionpedia_yolo(
    splits: Sequence[str] = ("val",),
    output_dir: str | None = None,
    limit: int | None = None,
    smoke_test: bool = False,
    fashionpedia_dir: str | None = None,
) -> dict[str, Any]:
    """Convert selected Fashionpedia Parquet splits into 12-class YOLO dataset + summary JSON."""
    paths = get_paths_config()
    model_cfg = get_model_config()
    class_cfg = get_class_mapping_config()
    seed = int(model_cfg.get("seed", 42))
    seed_everything(seed)

    if smoke_test and limit is None:
        limit = 100

    fp_root = Path(fashionpedia_dir or paths["raw"]["fashionpedia_dir"])
    infos_path = fp_root / "dataset_infos.json"
    parquet_dir = fp_root / "data"

    fp_names = load_fashionpedia_category_names(infos_path)
    fp_id_to_det_id = build_fp_id_to_detector_id_map(fp_names, class_cfg)
    det_classes = {int(k): str(v) for k, v in class_cfg["detector_classes"].items()}

    out_dir = resolve_fashionpedia_output_dir(
        paths, smoke_test=smoke_test, output_override=output_dir
    )
    summary_path = resolve_fashionpedia_summary_path(
        paths, smoke_test=smoke_test, smoke_out_dir=out_dir
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    split_stats: dict[str, Any] = {}
    class_box_counts: dict[int, int] = defaultdict(int)
    class_image_counts: dict[int, int] = defaultdict(int)

    total_images = 0
    images_with_boxes = 0
    images_without_boxes = 0
    total_raw_boxes = 0
    kept_boxes_12class = 0
    dropped_non_target_boxes = 0
    dropped_degenerate_boxes = 0

    for split_name in splits:
        pq_files = sorted(parquet_dir.glob(f"{split_name}-*.parquet"))
        if not pq_files:
            raise FileNotFoundError(f"No Parquet shards found for split '{split_name}' in {parquet_dir}.")

        img_out_dir = out_dir / "images" / split_name
        lbl_out_dir = out_dir / "labels" / split_name
        img_out_dir.mkdir(parents=True, exist_ok=True)
        lbl_out_dir.mkdir(parents=True, exist_ok=True)

        sp_images = 0
        sp_kept = 0
        sp_dropped_non_target = 0
        sp_dropped_degen = 0
        sp_without_boxes = 0

        for pq_file in pq_files:
            pf = pq.ParquetFile(pq_file)
            for batch in pf.iter_batches(
                batch_size=256,
                columns=["image_id", "image", "width", "height", "objects"],
            ):
                rows = batch.to_pylist()
                for row in rows:
                    if limit is not None and sp_images >= limit:
                        break

                    img_id = int(row["image_id"])
                    img_bytes = row["image"]["bytes"]
                    img_path = img_out_dir / f"{img_id}.jpg"
                    lbl_path = lbl_out_dir / f"{img_id}.txt"

                    actual_w, actual_h = _write_rgb_jpeg_and_size(img_bytes, img_path)

                    objs = row["objects"] or {}
                    cats = objs.get("category") or []
                    bboxes = objs.get("bbox") or []

                    yolo_lines: list[str] = []
                    seen_cls_in_image: set[int] = set()

                    for raw_cat, raw_box in zip(cats, bboxes):
                        total_raw_boxes += 1
                        det_id = fp_id_to_det_id.get(int(raw_cat))
                        if det_id is None:
                            dropped_non_target_boxes += 1
                            sp_dropped_non_target += 1
                            continue

                        norm_box = xyxy_to_yolo_norm(raw_box, actual_w, actual_h)
                        if norm_box is None:
                            dropped_degenerate_boxes += 1
                            sp_dropped_degen += 1
                            continue

                        cx, cy, bw, bh = norm_box
                        yolo_lines.append(f"{det_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
                        kept_boxes_12class += 1
                        sp_kept += 1
                        class_box_counts[det_id] += 1
                        seen_cls_in_image.add(det_id)

                    lbl_path.write_text("\n".join(yolo_lines), encoding="utf-8")

                    for cid in seen_cls_in_image:
                        class_image_counts[cid] += 1

                    sp_images += 1
                    total_images += 1
                    if yolo_lines:
                        images_with_boxes += 1
                    else:
                        images_without_boxes += 1
                        sp_without_boxes += 1

                if limit is not None and sp_images >= limit:
                    break
            if limit is not None and sp_images >= limit:
                break

        split_stats[split_name] = {
            "images": sp_images,
            "images_without_boxes": sp_without_boxes,
            "kept_boxes_12class": sp_kept,
            "dropped_non_target_boxes": sp_dropped_non_target,
            "dropped_degenerate_boxes": sp_dropped_degen,
        }

    train_rel = "images/train" if "train" in splits else f"images/{splits[0]}"
    val_rel = "images/val" if "val" in splits else f"images/{splits[0]}"
    dataset_yaml_data = {
        "path": str(out_dir.resolve()),
        "train": train_rel,
        "val": val_rel,
        "names": {int(k): det_classes[int(k)] for k in sorted(det_classes)},
    }
    dataset_yaml_path = out_dir / "dataset.yaml"
    dataset_yaml_path.write_text(
        yaml.safe_dump(dataset_yaml_data, sort_keys=False, allow_unicode=False),
        encoding="utf-8",
    )

    per_class_distribution = [
        {
            "class_id": cid,
            "class_name": det_classes[cid],
            "box_count": int(class_box_counts[cid]),
            "image_count": int(class_image_counts[cid]),
        }
        for cid in sorted(det_classes)
    ]

    summary = {
        "seed": seed,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "mode": "smoke" if smoke_test else "full",
        "splits_exported": list(splits),
        "bbox_source_format": "pascal_voc_xyxy_pixel",
        "output_dir": str(out_dir),
        "dataset_yaml": str(dataset_yaml_path),
        "num_fashionpedia_raw_classes": len(fp_names),
        "num_mapped_raw_classes": len(fp_id_to_det_id),
        "num_target_detector_classes": len(det_classes),
        "total_images": total_images,
        "images_with_boxes": images_with_boxes,
        "images_without_boxes": images_without_boxes,
        "total_raw_boxes": total_raw_boxes,
        "kept_boxes_12class": kept_boxes_12class,
        "dropped_non_target_boxes": dropped_non_target_boxes,
        "dropped_degenerate_boxes": dropped_degenerate_boxes,
        "split_breakdown": split_stats,
        "per_class_distribution": per_class_distribution,
    }

    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )
    print(
        f"[TASK-CV-04A] Exported {total_images} images ({kept_boxes_12class} 12-class boxes, "
        f"dropped {dropped_non_target_boxes} non-target, {dropped_degenerate_boxes} degenerate) -> {out_dir}"
    )
    print(f"[TASK-CV-04A] Summary written to {summary_path}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare Fashionpedia 12-class YOLO dataset from Parquet.")
    parser.add_argument("--splits", nargs="+", choices=["train", "val"], default=["val"])
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--fashionpedia-dir", type=str, default=None)
    args = parser.parse_args()

    prepare_fashionpedia_yolo(
        splits=args.splits,
        output_dir=args.output_dir,
        limit=args.limit,
        smoke_test=args.smoke_test,
        fashionpedia_dir=args.fashionpedia_dir,
    )


if __name__ == "__main__":
    main()
