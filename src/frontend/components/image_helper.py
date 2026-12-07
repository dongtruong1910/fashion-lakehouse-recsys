"""Local, API and generated image fallbacks for catalog products."""

from __future__ import annotations

from io import BytesIO
import inspect
from pathlib import Path
from typing import Any, Mapping
from urllib.parse import quote

from PIL import Image, ImageDraw, ImageFont


PROJECT_ROOT = Path(__file__).resolve().parents[3]
IMAGE_ROOT = PROJECT_ROOT / "data" / "raw" / "hm" / "images"


def make_placeholder(product: Mapping | None = None, size: tuple[int, int] = (360, 360)) -> Image.Image:
    """Return a readable product card when an H&M photo is unavailable."""
    product = product or {}
    image = Image.new("RGB", size, "#eef2f7")
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((12, 12, size[0] - 12, size[1] - 12), radius=20, outline="#b5c4d6", width=2)
    font = ImageFont.load_default()
    lines = [
        str(product.get("detector_class") or "FASHION").upper(),
        str(product.get("prod_name") or "Image unavailable")[:35],
        str(product.get("article_id") or "")[:20],
        str(product.get("colour_group_name") or "")[:25],
    ]
    y = max(20, size[1] // 2 - 35)
    for index, line in enumerate(lines):
        if line:
            draw.text((24, y + index * 24), line, fill="#172842", font=font)
    return image


def _safe_local_path(rel_path: str) -> Path | None:
    if not rel_path:
        return None
    root = IMAGE_ROOT.resolve()
    candidate = (root / rel_path.replace("\\", "/")).resolve()
    if not candidate.is_relative_to(root):
        return None
    return candidate


def load_product_image(
    product: Mapping | str | None,
    api_base_url: str | None = None,
    size: tuple[int, int] = (360, 360),
) -> Image.Image:
    """Load a product photo or return a PIL placeholder without raising for missing files."""
    info = {"image_rel_path": product} if isinstance(product, str) else dict(product or {})
    rel_path = str(info.get("image_rel_path") or "").strip()
    local_path = _safe_local_path(rel_path)
    if local_path and local_path.is_file():
        try:
            with Image.open(local_path) as photo:
                return photo.convert("RGB")
        except (OSError, ValueError):
            pass

    if rel_path and api_base_url and local_path:
        try:
            import httpx

            safe_url = f"{api_base_url.rstrip('/')}/api/v1/images/{quote(rel_path.replace(chr(92), '/'), safe='/')}"
            response = httpx.get(safe_url, timeout=3.0, follow_redirects=False)
            response.raise_for_status()
            with Image.open(BytesIO(response.content)) as photo:
                return photo.convert("RGB")
        except (OSError, ValueError, Exception):
            # A missing image must never interrupt browsing the catalog.
            pass
    return make_placeholder(info, size=size)


def render_image_compat(
    image: Any,
    *,
    caption: str | None = None,
    full_width: bool = True,
) -> None:
    """Render an image cleanly across Streamlit 1.35..1.68+ without deprecated width kwargs."""
    import streamlit as st

    params = inspect.signature(st.image).parameters
    kwargs: dict[str, Any] = {}
    if caption is not None:
        kwargs["caption"] = caption
    if "use_container_width" in params:
        kwargs["use_container_width"] = bool(full_width)
    elif "width" in params:
        if full_width:
            kwargs["width"] = "stretch"
    elif "use_column_width" in params:
        kwargs["use_column_width"] = bool(full_width)
    st.image(image, **kwargs)


