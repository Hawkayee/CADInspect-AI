import io
import json
import numpy as np
import pytest
from PIL import Image
from src.custom_input import load_custom_bytes


def png(data):
    output = io.BytesIO(); Image.fromarray(data).save(output, format='PNG'); return output.getvalue()


def test_transparent_mask_background_and_partial_alpha():
    image = png(np.zeros((32,32,3), np.uint8))
    mask = np.zeros((32,32,4), np.uint8)
    mask[:,:,:3] = 99  # Fully transparent pixels must not become labels.
    mask[4:20,4:20] = [7,0,0,255]
    mapping = json.dumps({'components':[{'id':7,'name':'part'}]}).encode()
    _, labels, _, _ = load_custom_bytes(image, png(mask), mapping, image)
    assert labels[0,0] == 0 and labels[10,10] == 7
    mask[0,0,3] = 128
    with pytest.raises(ValueError, match='Partially transparent'):
        load_custom_bytes(image, png(mask), mapping, image)
