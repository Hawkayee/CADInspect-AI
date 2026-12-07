"""Explore edge-based affine ECC without promoting the transform to a decision."""
from pathlib import Path
import json
import time
import cv2
import numpy as np
from src.dataset import discover


def run(cad, photo):
    height, width = cad.shape[:2]
    scale = min(1., 1000 / max(height, width))
    size = (round(width * scale), round(height * scale))
    images = [cv2.cvtColor(cv2.resize(im, size), cv2.COLOR_BGR2GRAY) for im in (cad, photo)]
    edges = [cv2.GaussianBlur(cv2.Canny(im, 40, 100).astype(np.float32) / 255., (9, 9), 1.5) for im in images]
    matrix = np.eye(2, 3, dtype=np.float32)
    start = time.perf_counter()
    try:
        correlation, matrix = cv2.findTransformECC(edges[0], edges[1], matrix, cv2.MOTION_AFFINE,
            (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-5), None, 5)
        aligned = cv2.warpAffine(edges[1], matrix, size, flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
        diagnostic = np.zeros((*edges[0].shape, 3), np.uint8)
        diagnostic[:, :, 0] = np.uint8(np.clip(edges[0] * 255 * 5, 0, 255))
        diagnostic[:, :, 1] = np.uint8(np.clip(aligned * 255 * 5, 0, 255))
        diagnostic[:, :, 2] = diagnostic[:, :, 0]
        return {'correlation': float(correlation), 'matrix': matrix.tolist(), 'accepted': False,
                'seconds': round(time.perf_counter()-start, 3), 'note': 'Experimental; no independent landmark validation'}, diagnostic
    except cv2.error as exc:
        return {'correlation': None, 'accepted': False, 'seconds': round(time.perf_counter()-start, 3),
                'error': str(exc)}, None


def main():
    root = Path('data'); output = Path('outputs/ecc_experiment'); output.mkdir(parents=True, exist_ok=True)
    for dataset in discover(root):
        cad = cv2.imread(str(dataset.cad), cv2.IMREAD_COLOR)
        folder = output / dataset.directory.relative_to(root)
        folder.mkdir(parents=True, exist_ok=True)
        for image in dataset.images:
            photo = cv2.imread(str(image), cv2.IMREAD_COLOR)
            report, diagnostic = run(cad, photo)
            (folder / (image.stem + '.json')).write_text(json.dumps(report, indent=2), encoding='utf-8')
            if diagnostic is not None and not cv2.imwrite(str(folder / (image.stem + '.png')), diagnostic):
                raise OSError('Could not save ECC diagnostic')
            print(image, report, flush=True)


if __name__ == '__main__':
    main()
