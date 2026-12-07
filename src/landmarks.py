"""Explicitly assisted planar registration from user-supplied correspondences."""
from __future__ import annotations

import cv2
import numpy as np


def register_landmarks(cad_shape: tuple, real_shape: tuple, pairs: list) -> tuple[np.ndarray, dict]:
    """Fit CAD-to-photo homography; landmarks are pixel-coordinate pairs.

    Five or more correspondences are required. Residual checks only assess the
    supplied landmarks; they do not establish accuracy on another surface.
    """
    if not isinstance(pairs, list) or not 5 <= len(pairs) <= 100:
        raise ValueError('Provide between 5 and 100 landmark pairs')
    try:
        source = np.array([item['cad'] for item in pairs], dtype=np.float64)
        target = np.array([item['real'] for item in pairs], dtype=np.float64)
    except (TypeError, KeyError, ValueError) as exc:
        raise ValueError('Each landmark must have cad and real [x, y] coordinates') from exc
    if source.shape != (len(pairs), 2) or target.shape != source.shape or not np.isfinite(source).all() or not np.isfinite(target).all():
        raise ValueError('Landmark coordinates must be finite [x, y] pairs')
    for points, shape, name in ((source, cad_shape, 'CAD'), (target, real_shape, 'real')):
        height, width = shape[:2]
        if np.any(points < 0) or np.any(points[:, 0] >= width) or np.any(points[:, 1] >= height):
            raise ValueError(f'{name} landmarks must be inside the image')
        hull = cv2.convexHull(points.astype(np.float32))
        if len(np.unique(points, axis=0)) != len(points) or cv2.contourArea(hull) / (width * height) < .01:
            raise ValueError(f'{name} landmarks must be distinct and cover at least 1% of the image')
    tolerance = max(2., .003 * max(real_shape[:2]))
    cv2.setRNGSeed(27)
    matrix, mask = cv2.findHomography(source, target, cv2.RANSAC, tolerance)
    if matrix is None or mask is None or not np.isfinite(matrix).all() or abs(np.linalg.det(matrix)) < 1e-12:
        raise ValueError('Could not estimate a stable landmark transform')
    selected = mask.ravel().astype(bool)
    errors = np.linalg.norm(cv2.perspectiveTransform(source.reshape(-1, 1, 2), matrix).reshape(-1, 2) - target, axis=1)
    if selected.sum() < 5 or selected.mean() < .8 or np.max(errors[selected]) > tolerance:
        raise ValueError('Landmark agreement is insufficient; check correspondences')
    ch, cw = cad_shape[:2]
    corners = np.float32([[[0, 0], [cw, 0], [cw, ch], [0, ch]]])
    projected = cv2.perspectiveTransform(corners, matrix)[0]
    area = abs(cv2.contourArea(projected)) / (real_shape[0] * real_shape[1])
    if not np.isfinite(projected).all() or not cv2.isContourConvex(projected) or not .1 < area < 5:
        raise ValueError('Landmark transform has implausible geometry')
    return matrix, {'method': 'manual landmarks', 'assisted': True, 'valid': True,
                    'matches': len(pairs), 'inliers': int(selected.sum()),
                    'inlier_ratio': round(float(selected.mean()), 3),
                    'median_error_px': round(float(np.median(errors[selected])), 3),
                    'max_error_px': round(float(np.max(errors[selected])), 3),
                    'fallback': None,
                    'warning': 'Human-assisted planar fit; landmark residual does not validate other surfaces'}
