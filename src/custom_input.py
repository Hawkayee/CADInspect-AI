"""Validated input adapter for compatible custom assemblies.

Mapping: {"components": [{"id": 1, "name": "..."}]} for integer
grayscale/index masks, or add "color": [R, G, B] for a color mask.
"""
from __future__ import annotations

import json
import io
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

MAX_BYTES = 50 * 1024 * 1024
MAX_PIXELS = 40_000_000


def _image(content: bytes, *, mask: bool = False) -> np.ndarray:
    if len(content) > MAX_BYTES:
        raise ValueError(f'Image exceeds {MAX_BYTES} bytes')
    try:
        with Image.open(io.BytesIO(content)) as original:
            if original.format not in ({'PNG', 'BMP'} if mask else {'PNG', 'BMP', 'JPEG'}):
                raise ValueError('Unsupported image format')
            if original.width * original.height > MAX_PIXELS:
                raise ValueError(f'Image exceeds {MAX_PIXELS} pixels')
            image = ImageOps.exif_transpose(original)
            if mask and image.mode in ('P', 'L'):
                labels = np.asarray(image).copy()
                if 'transparency' in image.info:
                    alpha = np.asarray(image.convert('RGBA'))[:, :, 3]
                    if np.any((alpha != 0) & (alpha != 255)):
                        raise ValueError('Partially transparent mask pixels are ambiguous')
                    labels[alpha == 0] = 0
                return labels
            if mask and image.mode not in ('RGB', 'RGBA'):
                raise ValueError(f'Unsupported mask mode {image.mode}; use 8-bit grayscale, indexed, or RGB')
            if mask:
                rgba = np.asarray(image.convert('RGBA')).copy()
                alpha = rgba[:, :, 3]
                if np.any((alpha != 0) & (alpha != 255)):
                    raise ValueError('Partially transparent mask pixels are ambiguous')
                rgba[alpha == 0, :3] = 0
                return rgba[:, :, :3]
            rgba = np.asarray(image.convert('RGBA'))
            rgb = rgba[:, :, :3].astype(np.float32) * (rgba[:, :, 3:4].astype(np.float32) / 255.)
            return cv2.cvtColor(rgb.astype(np.uint8), cv2.COLOR_RGB2BGR)
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError('Could not decode image') from exc


def load_custom(cad_path: Path, mask_path: Path, mapping_path: Path, photo_path: Path):
    """Return CAD BGR, uint8 label map, normalized entries and photo BGR."""
    for path in (cad_path, mask_path, photo_path):
        if path.stat().st_size > MAX_BYTES:
            raise ValueError(f'Image exceeds {MAX_BYTES} bytes: {path.name}')
    if mapping_path.stat().st_size > 1_000_000:
        raise ValueError('Mapping exceeds 1 MB')
    return load_custom_bytes(cad_path.read_bytes(), mask_path.read_bytes(), mapping_path.read_bytes(), photo_path.read_bytes())


def load_photo_bytes(content: bytes) -> np.ndarray:
    """Decode a photo with byte, format, pixel and EXIF checks."""
    return _image(content)


def load_custom_bytes(cad_bytes: bytes, mask_bytes: bytes, mapping_bytes: bytes, photo_bytes: bytes):
    """Decode bounded untrusted uploads in memory without using their names."""
    if len(mapping_bytes) > 1_000_000:
        raise ValueError('Mapping exceeds 1 MB')
    try:
        mapping = json.loads(mapping_bytes.decode('utf-8-sig'))
    except (ValueError, UnicodeError) as exc:
        raise ValueError('Invalid mapping JSON') from exc
    if not isinstance(mapping, dict):
        raise ValueError('Mapping must be a JSON object')
    raw = mapping.get('components')
    if raw is None and len(mapping) == 1:
        raw = next(iter(mapping.values()))
    if not isinstance(raw, list) or not raw or len(raw) > 255:
        raise ValueError('Mapping must contain 1 to 255 components')
    entries = []
    for item in raw:
        if not isinstance(item, dict):
            raise ValueError('Each component must be an object')
        value = item.get('id', item.get('StencilValue'))
        name = item.get('name', item.get('Name'))
        if type(value) is not int or not 1 <= value <= 255 or not isinstance(name, str) or not name.strip():
            raise ValueError('Each component needs a nonempty name and integer id in 1..255')
        entries.append({'StencilValue': value, 'Name': name, 'color': item.get('color')})
    ids = [e['StencilValue'] for e in entries]
    if len(set(ids)) != len(ids):
        raise ValueError('Duplicate component IDs')
    cad, mask, photo = _image(cad_bytes), _image(mask_bytes, mask=True), _image(photo_bytes)
    if cad.shape[:2] != mask.shape[:2]:
        raise ValueError('CAD and mask dimensions must match after EXIF orientation')
    if mask.ndim == 2:
        labels = mask
    elif all(e['color'] is not None for e in entries):
        labels = np.zeros(mask.shape[:2], np.uint8)
        colors = []
        for entry in entries:
            color = entry['color']
            if not isinstance(color, list) or len(color) != 3 or any(type(v) is not int or v < 0 or v > 255 for v in color):
                raise ValueError('Colors must be RGB integer triples')
            colors.append(tuple(color))
            labels[np.all(mask == color, axis=2)] = entry['StencilValue']
        if len(set(colors)) != len(colors) or (0, 0, 0) in colors:
            raise ValueError('Component colors must be unique and not black')
        if np.any((labels == 0) & np.any(mask != 0, axis=2)):
            raise ValueError('Mask contains unmapped colors; background must be black')
    elif all(e['color'] is None for e in entries) and not np.any(mask[:, :, 1:]):
        labels = mask[:, :, 0]
    else:
        raise ValueError('RGB masks need explicit colors for every component or red-channel stencil encoding')
    unknown = set(np.unique(labels).tolist()) - {0, *ids}
    if unknown:
        raise ValueError(f'Mask contains unmapped IDs: {sorted(unknown)}')
    return cad, labels, entries, photo
