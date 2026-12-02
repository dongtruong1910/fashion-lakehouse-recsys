"""Draw YOLO garment detections and visually emphasize the chosen box."""

from __future__ import annotations

from io import BytesIO
from typing import Mapping, Sequence

from PIL import Image, ImageDraw, ImageFont


def draw_bounding_boxes(
    image: Image.Image | bytes,
    detections: Sequence[Mapping],
    selected_box_id: int | None = None,
) -> Image.Image:
    """Draw absolute xyxy boxes on a copy of the RGB image."""
    source = Image.open(BytesIO(image)) if isinstance(image, bytes) else image
    rendered = source.convert("RGB").copy()
    draw = ImageDraw.Draw(rendered)
    font = ImageFont.load_default()
    for index, box in enumerate(detections):
        coords = box.get("bbox_xyxy") or []
        if len(coords) != 4:
            continue
        try:
            x1, y1, x2, y2 = (float(value) for value in coords)
        except (TypeError, ValueError):
            continue
        # The serving model may emit either normalized [0, 1] or pixel xyxy.
        if 0 <= x1 <= 1 and 0 <= x2 <= 1 and 0 <= y1 <= 1 and 0 <= y2 <= 1:
            x1, x2 = x1 * rendered.width, x2 * rendered.width
            y1, y2 = y1 * rendered.height, y2 * rendered.height
        x1 = max(0, min(rendered.width - 1, x1))
        x2 = max(0, min(rendered.width - 1, x2))
        y1 = max(0, min(rendered.height - 1, y1))
        y2 = max(0, min(rendered.height - 1, y2))
        if x2 <= x1 or y2 <= y1:
            continue
        box_id = box.get("box_id", index)
        chosen = box_id == selected_box_id
        color = "#169b62" if chosen else ("#f39c35" if index % 2 == 0 else "#3186d6")
        draw.rectangle((x1, y1, x2, y2), outline=color, width=5 if chosen else 3)
        label = f"#{box_id} {box.get('detector_class', 'item')} {float(box.get('confidence', 0)):.0%}"
        bounds = draw.textbbox((0, 0), label, font=font)
        label_width = bounds[2] - bounds[0] + 12
        label_height = bounds[3] - bounds[1] + 8
        top = max(0, y1 - label_height)
        draw.rectangle((x1, top, min(rendered.width, x1 + label_width), top + label_height), fill=color)
        draw.text((x1 + 6, top + 4), label, fill="white", font=font)
    return rendered

