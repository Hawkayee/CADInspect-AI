"""Discover local dataset groups and decode their stencil mappings."""
from dataclasses import dataclass
import json
from pathlib import Path
import cv2
import numpy as np


@dataclass(frozen=True)
class Dataset:
    directory: Path
    mapping: Path
    mask: Path
    cad: Path
    images: tuple[Path, ...]
    warning: str = ""


def discover(root: Path) -> list[Dataset]:
    result = []
    for mapping in sorted(root.rglob('*.json')):
        folder = mapping.parent
        try:
            content = json.loads(mapping.read_text(encoding='utf-8-sig'))
            if not isinstance(content, dict) or len(content) != 1:
                continue
            key, entries = next(iter(content.items()))
            if not isinstance(entries, list) or not all(isinstance(x, dict) and 'StencilValue' in x and 'Name' in x for x in entries):
                continue
            masks = sorted(folder.glob('*.bmp'))
            if Path(key).name != key:
                raise ValueError(f'{mapping}: mask filename must not contain a path')
            mask = folder / key
            warning = ''
            if not mask.exists():
                if len(masks) != 1:
                    raise ValueError(f'{mapping}: mask {key} is missing and fallback is ambiguous')
                mask = masks[0]
                warning = f'Mapping references {key}; using the only BMP {mask.name}.'
            cad = sorted(folder.glob('FG*.png'))
            photos = sorted(folder.glob('BG*.png'))
            if len(cad) != 1 or not photos:
                raise ValueError(f'{folder}: expected one FG PNG and at least one BG PNG')
            result.append(Dataset(folder, mapping, mask, cad[0], tuple(photos), warning))
        except json.JSONDecodeError as exc:
            raise ValueError(f'Invalid mapping {mapping}: {exc}') from exc
    return result


def load(dataset: Dataset):
    raw = json.loads(dataset.mapping.read_text(encoding='utf-8-sig'))
    entries = next(iter(raw.values()))
    ids = [x['StencilValue'] for x in entries]
    if (any(type(i) is not int or i <= 0 or i > 255 for i in ids)
            or len(ids) != len(set(ids))):
        raise ValueError('Stencil values must be unique integers in 1..255')
    mask = cv2.imread(str(dataset.mask), cv2.IMREAD_COLOR)
    cad = cv2.imread(str(dataset.cad), cv2.IMREAD_COLOR)
    if mask is None or cad is None:
        raise ValueError('Could not read CAD image or mask')
    if mask.shape[:2] != cad.shape[:2]:
        raise ValueError('CAD and mask dimensions differ')
    if np.any(mask[:, :, :2]):
        raise ValueError('Expected a red-channel stencil mask; other channels are nonzero')
    unknown = set(np.unique(mask[:, :, 2]).tolist()) - {0, *ids}
    if unknown:
        raise ValueError(f'Mask contains unmapped stencil values: {sorted(unknown)}')
    return cad, mask[:, :, 2], entries
