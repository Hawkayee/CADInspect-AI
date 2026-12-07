import numpy as np
import pytest
from src.landmarks import register_landmarks
from src.inspection import inspect


def test_manual_landmarks_known_translation():
    coords = [[10, 10], [90, 10], [90, 90], [10, 90], [50, 50], [30, 70]]
    pairs = [{'cad': p, 'real': [p[0] + 5, p[1] + 3]} for p in coords]
    matrix, quality = register_landmarks((120, 120, 3), (120, 120, 3), pairs)
    assert quality['assisted'] and quality['inliers'] == 6
    assert np.allclose(matrix / matrix[2, 2], [[1, 0, 5], [0, 1, 3], [0, 0, 1]], atol=.01)
    image = np.zeros((120, 120, 3), dtype=np.uint8)
    result = inspect(image, np.zeros((120, 120), dtype=np.uint8), [], image, landmarks=pairs)
    assert result.alignment['assisted']


@pytest.mark.parametrize('pairs', [
    [{'cad': [i, i], 'real': [i, i]} for i in range(6)],
    [{'cad': [1, 1], 'real': [1, 1]}] * 5,
    [{'cad': [float('nan'), 1], 'real': [1, 1]}] * 5,
    [{'cad': [1, 1], 'real': [1, 1]}] * 4,
])
def test_bad_landmarks_rejected(pairs):
    with pytest.raises(ValueError):
        register_landmarks((120, 120, 3), (120, 120, 3), pairs)


def test_assisted_synthetic_present_and_removed_are_distinct():
    rng = np.random.default_rng(53)
    cad = np.zeros((160, 160, 3), dtype=np.uint8)
    cad[20:60, 20:60] = rng.integers(0, 256, (40, 40, 3), dtype=np.uint8)
    cad[90:130, 90:130] = rng.integers(0, 256, (40, 40, 3), dtype=np.uint8)
    real = cad.copy(); real[90:130, 90:130] = 0
    labels = np.zeros((160, 160), dtype=np.uint8)
    labels[20:60, 20:60] = 1; labels[90:130, 90:130] = 2
    coords = [[5,5], [150,5], [150,150], [5,150], [80,80]]
    pairs = [{'cad': p, 'real': p} for p in coords]
    result = inspect(cad, labels, [{'Name':'one','StencilValue':1}, {'Name':'two','StencilValue':2}], real, landmarks=pairs)
    assert result.table.status.tolist() == ['present', 'uncertain']
    assert result.table.ssim.iloc[0] > result.table.ssim.iloc[1]
    assert result.alignment['assisted']
