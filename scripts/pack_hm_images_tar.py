"""Pack H&M 256x256 images into an uncompressed `.tar` archive for fast Google Drive -> Colab SSD I/O.

Avoids reading 105K small image files directly over Google Drive FUSE (INFRA_AND_COLAB_GUIDE.md Section 4).
Supports two modes:
- `val-test`: Packs only `val` + `test` split images (~15.6K files, ~350 MB) + `hm_split_v1.parquet`.
- `full`: Packs all `has_image == True` images (~105.1K files, ~2.3 GB) + `hm_split_v1.parquet`.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import tarfile
import time
from typing import Any

import pandas as pd

repo_root = Path(__file__).resolve().parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from src.utils.config import get_paths_config


def collect_images_to_pack(
    split_parquet: Path,
    images_dir: Path,
    mode: str = "val-test",
) -> list[tuple[Path, str]]:
    """Return `(src_abs_path, tar_arcname)` pairs for the selected packing mode."""
    df = pd.read_parquet(split_parquet)
    sub = df[df["has_image"] == True].copy()  # noqa: E712
    if mode == "val-test":
        sub = sub[sub["split"].isin(["val", "test"])]
    elif mode != "full":
        raise ValueError(f"Unsupported mode '{mode}': expected 'val-test' or 'full'.")

    entries: list[tuple[Path, str]] = []
    for rel in sub["image_rel_path"].astype(str).tolist():
        src = images_dir / rel
        if src.is_file():
            entries.append((src, f"images/{rel.replace('\\', '/')}"))
    return entries


def pack_hm_images_tar(
    mode: str = "val-test",
    output_path: str | None = None,
    split_parquet: str | None = None,
    images_dir: str | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Create uncompressed `.tar` bundle containing selected images and `hm_split_v1.parquet`."""
    t0 = time.perf_counter()
    paths = get_paths_config()
    split_pq = Path(split_parquet or paths["splits"]["hm_product_split"])
    img_dir = Path(images_dir or paths["raw"]["images_dir"])

    default_out = Path("data/colab_bundles") / (
        "hm_val_test_256.tar" if mode == "val-test" else "hm_full_256.tar"
    )
    out_tar = Path(output_path) if output_path else default_out

    entries = collect_images_to_pack(split_pq, img_dir, mode=mode)
    total_bytes = sum(p.stat().st_size for p, _ in entries) + split_pq.stat().st_size

    summary: dict[str, Any] = {
        "mode": mode,
        "dry_run": dry_run,
        "split_parquet": str(split_pq),
        "images_dir": str(img_dir),
        "output_tar": str(out_tar),
        "image_count": len(entries),
        "estimated_payload_mb": round(total_bytes / (1024.0 * 1024.0), 2),
    }

    if dry_run:
        summary["elapsed_sec"] = round(time.perf_counter() - t0, 3)
        print(
            f"[pack_hm_images_tar] DRY-RUN mode={mode}: {len(entries)} images "
            f"(~{summary['estimated_payload_mb']} MB) -> {out_tar}"
        )
        return summary

    out_tar.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(out_tar, mode="w") as tf:
        tf.add(split_pq, arcname="splits/hm_split_v1.parquet")
        for src, arcname in entries:
            tf.add(src, arcname=arcname)

    actual_mb = round(out_tar.stat().st_size / (1024.0 * 1024.0), 2)
    summary["actual_tar_mb"] = actual_mb
    summary["elapsed_sec"] = round(time.perf_counter() - t0, 3)
    print(
        f"[pack_hm_images_tar] Packed {len(entries)} images + split parquet ({actual_mb} MB) "
        f"-> {out_tar} in {summary['elapsed_sec']}s"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Pack H&M 256x256 images to .tar for Colab L4.")
    parser.add_argument("--mode", choices=["val-test", "full"], default="val-test")
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--split-parquet", type=str, default=None)
    parser.add_argument("--images-dir", type=str, default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    pack_hm_images_tar(
        mode=args.mode,
        output_path=args.output,
        split_parquet=args.split_parquet,
        images_dir=args.images_dir,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
