from pathlib import Path
import cv2
import numpy as np
import pytest
from src.dataset import discover, load
from src.inspection import inspect, register, draw_dashed_contours


@pytest.mark.skipif(not Path('data/0000.json').exists(), reason='Private assessment data is not included')
def test_discovery_and_stencil_data():
    datasets = discover(Path('data'))
    assert len(datasets) == 2
    for dataset in datasets:
        cad, labels, entries = load(dataset)
        assert labels.shape == cad.shape[:2]
        assert len(entries) == 32
        assert labels.max() <= 32
    assert any(dataset.warning for dataset in datasets)


def test_low_feature_registration_is_not_trusted():
    image = np.zeros((120, 120, 3), np.uint8)
    _, quality = register(image, image)
    assert not quality['valid']


def test_textured_identical_image_can_register():
    rng = np.random.default_rng(43)
    image = rng.integers(0, 256, (320, 320, 3), dtype=np.uint8)
    transform, quality = register(image, image.copy())
    assert quality['valid']
    assert quality['inliers'] >= 10
    assert np.allclose(transform / transform[2, 2], np.eye(3), atol=.02)


def test_orb_fallback_is_guarded_when_sift_unavailable(monkeypatch):
    class NoFeatures:
        def detectAndCompute(self, image, mask):
            return (), None
    monkeypatch.setattr(cv2, 'SIFT_create', lambda **kwargs: NoFeatures())
    rng = np.random.default_rng(44)
    image = rng.integers(0, 256, (320, 320, 3), dtype=np.uint8)
    matrix, quality = register(image, image.copy())
    assert quality['valid'] and quality['method'] == 'ORB homography'
    assert quality['inliers'] >= 10
    assert np.allclose(matrix / matrix[2, 2], np.eye(3), atol=.02)


def test_missing_stencil_is_not_observable_and_failed_alignment_is_uncertain():
    image = np.zeros((120, 120, 3), np.uint8)
    labels = np.zeros((120, 120), np.uint8); labels[40:60,40:60] = 1
    result = inspect(image, labels, [{'Name':'visible','StencilValue':1}, {'Name':'hidden','StencilValue':2}], image)
    assert result.table.status.tolist() == ['uncertain', 'not_observable']
    assert 'No stencil pixels' in result.table.reason.iloc[1]
    assert result.table.ssim.isna().all()
    assert result.table.edge_similarity.isna().all()
    assert result.table.cad_bbox_xywh.iloc[0] == '40,40,20,20'
    assert result.alignment['fallback'] == 'unverified size-only projection'


def test_invalid_real_image_is_rejected():
    with pytest.raises(ValueError):
        inspect(np.zeros((10,10,3), np.uint8), np.zeros((10,10), np.uint8), [], None)


def test_stencil_speckles_do_not_inflate_location():
    image = np.zeros((120, 120, 3), np.uint8)
    labels = np.zeros((120, 120), np.uint8)
    labels[40:60, 40:60] = 1
    labels[2, 2] = 1
    result = inspect(image, labels, [{'Name':'part','StencilValue':1}], image)
    assert result.table.cad_bbox_xywh.iloc[0] == '40,40,20,20'
    assert result.table.visible_pixels.iloc[0] == 401
    assert result.table.coherent_pixels.iloc[0] == 400


def test_fragmented_stencil_is_not_classified():
    image = np.zeros((120, 120, 3), np.uint8)
    labels = np.zeros((120, 120), np.uint8)
    labels[10:20, 10:20] = 1
    labels[90:100, 90:100] = 1
    result = inspect(image, labels, [{'Name':'part','StencilValue':1}], image)
    assert result.table.status.iloc[0] == 'uncertain'
    assert 'Fragmented' in result.table.reason.iloc[0]
    assert result.table.cad_bbox_xywh.iloc[0] is None
    assert len(__import__('json').loads(result.table.candidate_regions.iloc[0])) == 2


def test_dashed_contour_has_colored_segments_and_gaps():
    image = np.zeros((100, 100, 3), np.uint8)
    contour = np.array([[[10, 10]], [[90, 10]], [[90, 90]], [[10, 90]]], np.int32)
    draw_dashed_contours(image, [contour], color=(0, 0, 255), dash=10, gap=10, thickness=1)
    assert image[10, 15, 2] > 0
    assert image[10, 25, 2] == 0
