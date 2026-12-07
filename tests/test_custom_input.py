import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from src.custom_input import load_custom


@pytest.mark.parametrize('mode', ['L', 'P', 'RGB'])
def test_custom_masks(tmp_path: Path, mode: str):
    photo = np.full((64, 64, 3), 120, np.uint8)
    labels = np.zeros((64, 64), np.uint8); labels[15:35, 20:40] = 7
    Image.fromarray(photo).save(tmp_path / 'cad.png')
    Image.fromarray(photo).save(tmp_path / 'photo.jpg')
    mask = Image.fromarray(labels)
    if mode == 'P':
        mask = mask.convert('P')
    if mode == 'RGB':
        rgb = np.zeros((64, 64, 3), np.uint8); rgb[labels == 7] = [20, 40, 80]
        mask = Image.fromarray(rgb)
    mask.save(tmp_path / 'mask.png')
    part = {'id': 7, 'name': 'component'}
    if mode == 'RGB': part['color'] = [20, 40, 80]
    (tmp_path / 'mapping.json').write_text(json.dumps({'components':[part]}))
    cad, decoded, entries, real = load_custom(tmp_path/'cad.png', tmp_path/'mask.png', tmp_path/'mapping.json', tmp_path/'photo.jpg')
    assert np.array_equal(decoded, labels)
    assert cad.shape == real.shape and entries[0]['Name'] == 'component'


def test_unknown_custom_mask_id_rejected(tmp_path: Path):
    image = np.zeros((16, 16), np.uint8); image[0, 0] = 8
    Image.fromarray(image).save(tmp_path/'mask.png')
    Image.fromarray(image).convert('RGB').save(tmp_path/'cad.png')
    (tmp_path/'map.json').write_text(json.dumps({'components':[{'id':7,'name':'part'}]}))
    with pytest.raises(ValueError, match='unmapped'):
        load_custom(tmp_path/'cad.png', tmp_path/'mask.png', tmp_path/'map.json', tmp_path/'cad.png')
