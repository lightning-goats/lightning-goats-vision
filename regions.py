"""Shared box geometry and bounded review images. No model runtime required."""

from io import BytesIO


def iou(first, second):
    x1, y1, x2, y2 = first
    u1, v1, u2, v2 = second
    intersection = max(0, min(x2, u2) - max(x1, u1)) * max(0, min(y2, v2) - max(y1, v1))
    union = (x2 - x1) * (y2 - y1) + (u2 - u1) * (v2 - v1) - intersection
    return intersection / union if union else 0


def thumbnail(frame, max_edge, budget):
    from PIL import Image

    image = frame.copy()
    while max_edge >= 64:
        image.thumbnail((max_edge, max_edge), Image.Resampling.BILINEAR)
        data = BytesIO()
        image.save(data, "PNG", compress_level=2)
        if data.tell() <= budget:
            return data.getvalue()
        max_edge = max_edge * 3 // 4
    raise ValueError("Could not encode bounded thumbnail")


def padded_box(box, size, scale):
    left, top, right, bottom = box
    dx, dy = round((right - left) * scale), round((bottom - top) * scale)
    return (max(0, left - dx), max(0, top - dy), min(size[0], right + dx), min(size[1], bottom + dy))
