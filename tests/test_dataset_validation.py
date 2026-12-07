import json
from pathlib import Path
import cv2
import numpy as np
import pytest
from src.dataset import Dataset, load


def test_mask_rejects_unmapped_stencil(tmp_path: Path):
    cad = np.zeros((8, 8, 3), np.uint8)
    stencil = cad.copy(); stencil[1, 1, 2] = 2
    mapping = tmp_path / 'mapping.json'; mapping.write_text(json.dumps({'mask.bmp': [{'Name': 'one', 'StencilValue': 1}]}))
    cv2.imwrite(str(tmp_path / 'mask.bmp'), stencil)
    cv2.imwrite(str(tmp_path / 'cad.png'), cad)
    ds = Dataset(tmp_path, mapping, tmp_path / 'mask.bmp', tmp_path / 'cad.png', ())
    with pytest.raises(ValueError, match='unmapped stencil'):
        load(ds)
