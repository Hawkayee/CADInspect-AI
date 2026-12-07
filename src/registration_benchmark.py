"""Compare feature registrations without accepting their results as ground truth.

Run ``python -m src.registration_benchmark`` on the local demo dataset.
No fitted transform is used for inspection by this exploratory tool.
"""
from __future__ import annotations

import csv
import time
from pathlib import Path

import cv2
import numpy as np

from src.dataset import discover


def compare(cad: np.ndarray, photo: np.ndarray) -> list[dict]:
    """Return feature-matching diagnostics for raw and CLAHE image pairs."""
    h, w = cad.shape[:2]
    factor = min(1.0, 1500 / max(h, w))
    size = (round(w * factor), round(h * factor))
    gray_cad = cv2.cvtColor(cv2.resize(cad, size), cv2.COLOR_BGR2GRAY)
    gray_photo = cv2.cvtColor(cv2.resize(photo, size), cv2.COLOR_BGR2GRAY)
    rows = []
    for preprocessing in ('raw', 'clahe'):
        if preprocessing == 'clahe':
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            reference, target = clahe.apply(gray_cad), clahe.apply(gray_photo)
        else:
            reference, target = gray_cad, gray_photo
        for name in ('SIFT', 'AKAZE', 'ORB'):
            start = time.perf_counter()
            if name == 'AKAZE' and not hasattr(cv2, 'AKAZE_create'):
                rows.append({'method': name, 'preprocessing': preprocessing, 'keypoints_cad': None,
                             'keypoints_photo': None, 'matches': None, 'inliers': None,
                             'inlier_ratio': None, 'coverage': None, 'median_error_px': None,
                             'seconds': None})
                continue
            if name == 'SIFT':
                detector, norm = cv2.SIFT_create(nfeatures=5000, contrastThreshold=.015), cv2.NORM_L2
            elif name == 'ORB':
                detector, norm = cv2.ORB_create(nfeatures=5000), cv2.NORM_HAMMING
            else:
                detector, norm = cv2.AKAZE_create(), cv2.NORM_HAMMING
            a, da = detector.detectAndCompute(reference, None)
            b, db = detector.detectAndCompute(target, None)
            matches = [] if da is None or db is None else [
                pair[0] for pair in cv2.BFMatcher(norm).knnMatch(da, db, k=2)
                if len(pair) == 2 and pair[0].distance < .75 * pair[1].distance
            ]
            row = {'method': name, 'preprocessing': preprocessing, 'keypoints_cad': len(a),
                   'keypoints_photo': len(b), 'matches': len(matches), 'inliers': 0,
                   'inlier_ratio': 0.0, 'coverage': 0.0, 'median_error_px': None}
            if len(matches) >= 8:
                src = np.float32([a[m.queryIdx].pt for m in matches])
                dst = np.float32([b[m.trainIdx].pt for m in matches])
                cv2.setRNGSeed(27)
                matrix, inliers = cv2.findHomography(src, dst, cv2.RANSAC, 4.0)
                if matrix is not None and inliers is not None:
                    keep = inliers.ravel().astype(bool)
                    n = int(keep.sum())
                    predicted = cv2.perspectiveTransform(src.reshape(-1, 1, 2), matrix).reshape(-1, 2)
                    error = np.linalg.norm(predicted[keep] - dst[keep], axis=1)
                    coverage = cv2.contourArea(cv2.convexHull(src[keep])) / (size[0] * size[1]) if n >= 3 else 0
                    row.update(inliers=n, inlier_ratio=round(n / len(matches), 3),
                               coverage=round(float(coverage), 4),
                               median_error_px=round(float(np.median(error)), 3) if n else None)
            row['seconds'] = round(time.perf_counter() - start, 3)
            rows.append(row)
    return rows


def main() -> None:
    output = Path('outputs/registration_comparison.csv')
    output.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for ds in discover(Path('data')):
        cad = cv2.imread(str(ds.cad), cv2.IMREAD_COLOR)
        if cad is None:
            raise ValueError(f'Cannot read {ds.cad}')
        for image in ds.images:
            photo = cv2.imread(str(image), cv2.IMREAD_COLOR)
            if photo is None:
                raise ValueError(f'Cannot read {image}')
            for row in compare(cad, photo):
                row['image'] = str(image)
                rows.append(row)
                print(row, flush=True)
    with output.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    main()
