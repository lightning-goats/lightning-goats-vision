"""Shared box geometry and bounded review images. No model runtime required."""

from io import BytesIO

# Offline channel 13 experiments only. Coordinates are in source pixels.
PEN = (128, 0, 896, 720)
WIDE_PEN = (32, 0, 1184, 720)


def suppress(proposals, threshold=0.45, *, warnings=None):
    """Greedy suppression shared by the detector and anonymous replay."""
    selected = []
    for proposal in sorted(proposals, key=lambda p: p.score, reverse=True):
        for kept in selected:
            overlap = iou(proposal.box, kept.box)
            if overlap >= threshold:
                # A second strong, displaced proposal makes naming risky.
                # Preserve the original one-box output and never add a detection.
                if warnings is not None and proposal.score >= .40 and overlap <= .80:
                    warnings.add(tuple(kept.box))
                break
        else:
            selected.append(proposal)
    return selected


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


def views(width, height, *, tiled=False, tight=False):
    """Always retain the full view. The optional central strip is a saved-image trial."""
    regions = [(0, 0, width, height)]
    if tight:
        if tiled:
            raise ValueError("Choose one tile layout")
        side = min(height, max(1, round(width * .35)))
        top = (height - side) // 2
        for index in range(4):
            x = round(index * (width - side) / 3)
            regions.append((x, top, x + side, top + side))
    elif tiled:
        regions.extend((x, y, x + width - width // 3, y + height - height // 3)
                       for x in (0, width // 3) for y in (0, height // 3))
    return regions
