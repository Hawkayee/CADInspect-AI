"""Conservative 2D visual inspection; scores are similarities, not probabilities."""
from dataclasses import dataclass
import json
import cv2
import numpy as np
import pandas as pd
from scipy.ndimage import distance_transform_edt
from skimage.metrics import structural_similarity
from src.landmarks import register_landmarks


@dataclass
class Result:
    table: pd.DataFrame
    cad_overlay: np.ndarray
    real_overlay: np.ndarray
    alignment: dict


def _gray(im):
    return cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)


def draw_dashed_contours(image, contours, color=(40, 40, 240), *, dash=12, gap=8, thickness=3):
    """Draw dashed projected boundaries. No classification is implied."""
    if dash <= 0 or gap <= 0 or thickness <= 0:
        raise ValueError('Dash, gap and thickness must be positive')
    for contour in contours:
        points = np.asarray(contour, dtype=float).reshape(-1, 2)
        if len(points) < 2:
            continue
        phase = 0.0
        for a, b in zip(points, np.roll(points, -1, axis=0)):
            vector = b - a
            length = float(np.linalg.norm(vector))
            if length == 0:
                continue
            position = 0.0
            while position < length:
                active = phase < dash
                step = min((dash if active else dash + gap) - phase, length - position)
                if active and step > 0:
                    start = np.rint(a + vector * (position / length)).astype(int)
                    end = np.rint(a + vector * ((position + step) / length)).astype(int)
                    cv2.line(image, tuple(start), tuple(end), color, thickness, cv2.LINE_AA)
                position += step
                phase = (phase + step) % (dash + gap)


def register(cad, real):
    """Estimate CAD -> real homography, falling back to guarded ORB variants."""
    h, w = cad.shape[:2]
    rh, rw = real.shape[:2]
    scale = min(1., 1500 / max(w, h))
    cs = cv2.resize(cad, None, fx=scale, fy=scale)
    # Normalize real to CAD dimensions for feature matching.
    rs = cv2.resize(real, (cs.shape[1], cs.shape[0]))
    gray_cad, gray_real = _gray(cs), _gray(rs)
    meta = None
    H = np.eye(3)
    attempts = []
    for method in ('SIFT', 'ORB', 'ORB+CLAHE'):
        if method == 'SIFT':
            detector, norm = cv2.SIFT_create(nfeatures=5000, contrastThreshold=0.015), cv2.NORM_L2
        else:
            detector, norm = cv2.ORB_create(nfeatures=5000), cv2.NORM_HAMMING
        if method == 'ORB+CLAHE':
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            left, right = clahe.apply(gray_cad), clahe.apply(gray_real)
        else:
            left, right = gray_cad, gray_real
        a, da = detector.detectAndCompute(left, None)
        b, db = detector.detectAndCompute(right, None)
        current = {'method': method + ' homography', 'matches': 0, 'inliers': 0, 'inlier_ratio': 0., 'inlier_coverage': 0., 'median_error_px': None, 'valid': False}
        if da is not None and db is not None:
            pairs = cv2.BFMatcher(norm).knnMatch(da, db, k=2)
            good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < .75 * p[1].distance]
            current['matches'] = len(good)
            if len(good) >= 8:
                src = np.float32([a[m.queryIdx].pt for m in good]); dst = np.float32([b[m.trainIdx].pt for m in good])
                candidate, inliers = cv2.findHomography(src, dst, cv2.RANSAC, 4.)
                if candidate is not None and inliers is not None and np.isfinite(candidate).all():
                    mask = inliers.ravel().astype(bool)
                    count = int(mask.sum()); ratio = count / len(good)
                    matched = src[mask]
                    coverage = cv2.contourArea(cv2.convexHull(matched)) / (cs.shape[1] * cs.shape[0]) if count >= 3 else 0.
                    predicted = cv2.perspectiveTransform(src.reshape(-1, 1, 2), candidate).reshape(-1, 2)
                    error = float(np.median(np.linalg.norm(predicted[mask] - dst[mask], axis=1))) if count else float('inf')
                    current.update(inliers=count, inlier_ratio=round(ratio, 3), inlier_coverage=round(coverage, 4), median_error_px=round(error, 3))
                    corners = np.float32([[[0, 0], [cs.shape[1], 0], [cs.shape[1], cs.shape[0]], [0, cs.shape[0]]]])
                    projected = cv2.perspectiveTransform(corners, candidate)[0]
                    area = abs(cv2.contourArea(projected)) / (cs.shape[1] * cs.shape[0])
                    if count >= 10 and ratio >= .35 and coverage >= .02 and error <= 3 and .5 < area < 2 and np.isfinite(projected).all() and cv2.isContourConvex(projected.astype(np.float32)):
                        H = candidate; current['valid'] = True
        attempts.append(current)
        if meta is None:
            meta = current
        if current['valid']:
            meta = current
            break
    meta = dict(meta)
    meta['attempts'] = attempts
    s = np.diag([scale, scale, 1.]); t = np.diag([rw / cs.shape[1], rh / cs.shape[0], 1.])
    return t @ H @ s, meta


def inspect(cad, labels, entries, real, *, landmarks=None):
    if real is None or real.size == 0:
        raise ValueError('Real image could not be decoded')
    if landmarks is None:
        H, alignment = register(cad, real)
        alignment['assisted'] = False
        alignment['fallback'] = None if alignment['valid'] else 'unverified size-only projection'
    else:
        H, alignment = register_landmarks(cad.shape, real.shape, landmarks)
    # Work in CAD coordinates so the stencil stays exact; avoid interpolating labels.
    h, w = cad.shape[:2]
    inv = np.linalg.inv(H)
    warped = cv2.warpPerspective(real, inv, (w, h))
    valid = cv2.warpPerspective(np.ones(real.shape[:2], np.uint8), inv, (w, h), flags=cv2.INTER_NEAREST)
    cg, rg = _gray(cad), _gray(warped)
    cad_out, real_out = cad.copy(), real.copy()
    rows = []
    colors = {'present': (60, 200, 30), 'missing': (40, 40, 240), 'uncertain': (0, 185, 255)}
    for entry in entries:
        value, name = int(entry['StencilValue']), str(entry['Name'])
        component = (labels == value).astype(np.uint8)
        raw_pixels = int(component.sum())
        row = {'component': name, 'stencil': value, 'status': 'uncertain', 'reason': '', 'ssim': None, 'edge_similarity': None, 'visible_pixels': raw_pixels, 'coherent_pixels': 0, 'largest_region_fraction': None, 'cad_bbox_xywh': None, 'candidate_regions': None}
        if not raw_pixels:
            row.update(status='not_observable', reason='No stencil pixels in supplied CAD view; physical visibility is unknown'); rows.append(row); continue
        _, regions, stats, _ = cv2.connectedComponentsWithStats(component, 8)
        largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        area = int(stats[largest, cv2.CC_STAT_AREA])
        # Preserve meaningful disconnected regions in report metadata even when
        # we cannot determine which fragments are genuine geometry.
        significant = stats[1:][stats[1:, cv2.CC_STAT_AREA] >= max(20, area * .1)]
        row['candidate_regions'] = json.dumps(significant.tolist(), separators=(',', ':'))
        fraction = area / raw_pixels
        row.update(coherent_pixels=area, largest_region_fraction=round(fraction, 4))
        if area < 20 or fraction < .9:
            row['reason'] = 'Fragmented stencil; reliable component location unavailable'
            rows.append(row); continue
        component = (regions == largest).astype(np.uint8)
        ys, xs = np.where(component)
        x0, x1, y0, y1 = xs.min(), xs.max()+1, ys.min(), ys.max()+1
        row['cad_bbox_xywh'] = f'{x0},{y0},{x1-x0},{y1-y0}'
        pad = max(8, int(max(x1-x0, y1-y0)*.2)); x0=max(0,x0-pad); y0=max(0,y0-pad); x1=min(w,x1+pad); y1=min(h,y1+pad)
        cm = component[y0:y1,x0:x1].astype(bool); ca = cg[y0:y1,x0:x1]; ra = rg[y0:y1,x0:x1]
        visible = float(valid[y0:y1,x0:x1][cm].mean())
        if max(ca.shape) > 1000:
            factor = 1000 / max(ca.shape)
            size = (max(1, round(ca.shape[1]*factor)), max(1, round(ca.shape[0]*factor)))
            ca = cv2.resize(ca, size, interpolation=cv2.INTER_AREA)
            ra = cv2.resize(ra, size, interpolation=cv2.INTER_AREA)
            cm = cv2.resize(cm.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST).astype(bool)
        if not cm.any():
            row['reason'] = 'Insufficient visible area after resizing'; rows.append(row); continue
        if alignment['valid'] and visible >= .95 and min(ca.shape) >= 7:
            _, smap = structural_similarity(ca, ra, data_range=255, full=True)
            ssim = float(smap[cm].mean())
            ce = cv2.Canny(ca, 40, 100) > 0; re = cv2.Canny(ra, 40, 100) > 0
            # Do not credit arbitrary nearby background edges as component evidence.
            ref = ce & cm
            edge = float(np.exp(-distance_transform_edt(~re)[ref].mean()/3)) if ref.any() and re.any() else 0.
            row.update(ssim=round(ssim,3), edge_similarity=round(edge,3))
        else:
            ssim, edge = 0., 0.
        if not alignment['valid']:
            row['reason'] = 'Registration quality insufficient; manual review required'
        elif visible < .95 or len(xs) < 20 or min(ca.shape) < 7:
            row['reason'] = 'Insufficient visible area or resolution'
        elif edge >= .55 and ssim >= .25:
            row['status'] = 'present'; row['reason'] = 'Structural and edge evidence'
        else:
            row['reason'] = 'Weak or conflicting appearance evidence; absence cannot be distinguished from occlusion'
        contours, _ = cv2.findContours(component, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        color = colors[row['status']]
        cv2.drawContours(cad_out, contours, -1, color, 3)
        transformed = [np.int32(cv2.perspectiveTransform(c.astype(np.float32), H)) for c in contours]
        if row['status'] == 'missing':
            draw_dashed_contours(real_out, transformed, color)
        else:
            cv2.drawContours(real_out, transformed, -1, color, 3)
        rows.append(row)
    if not alignment['valid'] or alignment.get('assisted'):
        scale = max(.5, min(real.shape[:2]) / 1100)
        message = ('ASSISTED ALIGNMENT - MANUAL REVIEW' if alignment.get('assisted')
                   else 'UNVERIFIED PROJECTION - MANUAL REVIEW')
        (tw, th), baseline = cv2.getTextSize(message, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
        cv2.rectangle(real_out, (0, 0), (min(real.shape[1]-1, tw+20), th+baseline+20), (0, 0, 0), -1)
        cv2.putText(real_out, message, (10, th+8), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 185, 255), 2, cv2.LINE_AA)
    return Result(pd.DataFrame(rows), cad_out, real_out, alignment)
