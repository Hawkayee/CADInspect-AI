"""Assisted CAD-to-reference and reference-to-target inspection.

Reference-present IDs and held-out calibration points are user assertions, not
independent ground truth. A changed patch is never classified as missing.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from skimage.metrics import structural_similarity
from scipy.ndimage import distance_transform_edt

from src.custom_input import load_custom, load_photo_bytes
from src.landmarks import register_landmarks
from src.inspection import draw_dashed_contours


def file_hash(path: Path) -> str:
    with path.open('rb') as handle:
        return hashlib.file_digest(handle,'sha256').hexdigest()


def calibration_template(cad: Path, mask: Path, mapping: Path, reference: Path, target: Path) -> dict:
    """Create an empty, file-bound form; no component state is inferred."""
    paths={'cad_sha256':cad,'mask_sha256':mask,'mapping_sha256':mapping,'reference_sha256':reference,'target_sha256':target}
    return {'_instructions':[
                'Coordinates are [x,y] pixels after EXIF orientation.',
                'fit needs at least 5 pairs {"cad":[x,y],"real":[x,y]}; check needs at least 3 different spatially spread pairs.',
                'A separate person must review points before setting independent_reviewed to true and entering reviewer.',
                'reference_present_ids and target_visible_ids are reviewer assertions about inputs, not output labels.',
                'empty_examples maps a stencil ID to {"path":"relative filename","sha256":"file digest"} for an independent reviewed empty-location photograph.',
                'An empty example cannot be the target. Thresholds are experimental and do not prove physical absence.'
            ], **{key:file_hash(path) for key,path in paths.items()},
            'reviewer':'', 'independent_reviewed':False, 'fit':[], 'check':[], 'reference_present_ids':[],
            'target_visible_ids':[], 'empty_examples':{}}


def photo_registration(reference: np.ndarray, target: np.ndarray, region: np.ndarray):
    """Estimate reference-to-target motion using features on the assembly."""
    h, w = reference.shape[:2]
    th, tw = target.shape[:2]
    scale = min(1., 1500 / max(h, w))
    size = (round(w * scale), round(h * scale))
    ref = cv2.cvtColor(cv2.resize(reference, size), cv2.COLOR_BGR2GRAY)
    dst = cv2.cvtColor(cv2.resize(target, size), cv2.COLOR_BGR2GRAY)
    roi = cv2.resize(region, size, interpolation=cv2.INTER_NEAREST)
    detector = cv2.SIFT_create(nfeatures=6000, contrastThreshold=.01)
    kp1, des1 = detector.detectAndCompute(ref, roi)
    kp2, des2 = detector.detectAndCompute(dst, None)
    quality = {'method': 'reference-photo SIFT homography', 'matches': 0, 'inliers': 0,
               'inlier_ratio': 0., 'object_coverage': 0., 'median_error_px': None, 'valid': False}
    if des1 is None or des2 is None:
        return None, quality, None
    matcher = cv2.BFMatcher()
    pairs = matcher.knnMatch(des1, des2, k=2)
    reverse = {m.queryIdx:m.trainIdx for m in matcher.match(des2, des1)}
    good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < .75*p[1].distance
            and reverse.get(p[0].trainIdx) == p[0].queryIdx]
    quality['matches'] = len(good)
    if len(good) < 20:
        return None, quality, None
    src = np.float32([kp1[m.queryIdx].pt for m in good]); dest = np.float32([kp2[m.trainIdx].pt for m in good])
    # Withhold every fourth match from fitting. This checks internal consistency,
    # not independent human-reviewed alignment or non-planar surface accuracy.
    held_out = np.arange(len(good)) % 4 == 0
    fit_src, fit_dest = src[~held_out], dest[~held_out]
    cv2.setRNGSeed(27)
    H, inliers = cv2.findHomography(fit_src, fit_dest, cv2.RANSAC, 3.)
    if H is None or inliers is None or not np.isfinite(H).all():
        return None, quality, None
    keep = inliers.ravel().astype(bool)
    n = int(keep.sum())
    bx, by, bw, bh = cv2.boundingRect(roi)
    coverage = cv2.contourArea(cv2.convexHull(fit_src[keep])) / (bw*bh) if n >= 3 and bw and bh else 0.
    predicted = cv2.perspectiveTransform(fit_src.reshape(-1,1,2), H).reshape(-1,2)
    error = float(np.median(np.linalg.norm(predicted[keep]-fit_dest[keep], axis=1))) if n else float('inf')
    check = cv2.perspectiveTransform(src[held_out].reshape(-1,1,2),H).reshape(-1,2)
    check_error = np.linalg.norm(check-dest[held_out],axis=1)
    heldout_fraction = float((check_error <= 3.).mean())
    positions = fit_src[keep]
    quadrants = set((int(x >= bx+bw/2), int(y >= by+bh/2)) for x,y in positions)
    corners = np.float32([[[0,0],[size[0],0],[size[0],size[1]],[0,size[1]]]])
    projected = cv2.perspectiveTransform(corners, H)[0]
    area = abs(cv2.contourArea(projected)) / (size[0]*size[1])
    valid = bool(n >= 12 and n/len(fit_src) >= .6 and coverage >= .05 and error <= 2.5
                 and len(check_error) >= 5 and heldout_fraction >= .8 and len(quadrants) >= 3
                 and np.isfinite(projected).all() and cv2.isContourConvex(projected) and .5 < area < 2)
    quality.update(inliers=n, inlier_ratio=round(n/len(fit_src), 4), object_coverage=round(coverage, 4),
                   median_error_px=round(error, 3), heldout_matches=len(check_error),
                   heldout_within_3px=round(heldout_fraction,4), object_quadrants=len(quadrants),
                   heldout_p90_reference_px=round(float(np.percentile(check_error,90))/scale,3), valid=valid)
    fit_matches = [m for m,hold in zip(good,held_out) if not hold]
    subset = [m for m, yes in zip(fit_matches, keep) if yes][:80]
    visualization = cv2.drawMatches(cv2.cvtColor(ref, cv2.COLOR_GRAY2BGR), kp1,
                                     cv2.cvtColor(dst, cv2.COLOR_GRAY2BGR), kp2, subset, None,
                                     flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
    s = np.diag([scale, scale, 1.]); t = np.diag([tw/size[0], th/size[1], 1.])
    return t @ H @ s, quality, visualization


def calibration(cad_shape, ref_shape, data):
    """Return user-assisted transform with separate held-out point diagnostics."""
    if data is None:
        h,w = cad_shape[:2]; rh,rw = ref_shape[:2]
        return np.diag([rw/w, rh/h, 1.]), {'valid': False, 'assisted': False,
                'reason': 'No landmark calibration; size-only mapping is unverified'}
    if not isinstance(data, dict):
        raise ValueError('Calibration must be an object with fit and check lists')
    H, q = register_landmarks(cad_shape, ref_shape, data.get('fit'))
    checks = data.get('check', [])
    if not isinstance(checks, list) or len(checks) < 3:
        q.update(valid=False, reason='At least three held-out check points are required')
        return H, q
    try:
        a = np.asarray([p['cad'] for p in checks], np.float64)
        b = np.asarray([p['real'] for p in checks], np.float64)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError('Invalid check points') from exc
    fit = np.asarray([p['cad'] for p in data['fit']], np.float64)
    if a.shape != (len(checks),2) or b.shape != a.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('Check points must be finite coordinate pairs')
    if np.any(a < 0) or np.any(b < 0) or np.any(a[:,0] >= cad_shape[1]) or np.any(a[:,1] >= cad_shape[0]) or np.any(b[:,0] >= ref_shape[1]) or np.any(b[:,1] >= ref_shape[0]):
        raise ValueError('Check points must be within their respective images')
    if np.min(np.linalg.norm(a[:,None,:]-fit[None,:,:], axis=2)) < 5 or len(np.unique(a, axis=0)) != len(a):
        raise ValueError('Check points must be distinct and separate from fitting points')
    spread = cv2.contourArea(cv2.convexHull(a.astype(np.float32))) / (cad_shape[0]*cad_shape[1])
    pred = cv2.perspectiveTransform(a.reshape(-1,1,2), H).reshape(-1,2)
    errors = np.linalg.norm(pred-b, axis=1)
    tolerance = min(8., max(2., .002*max(ref_shape[:2])))
    reviewed = data.get('independent_reviewed') is True and isinstance(data.get('reviewer'), str) and bool(data['reviewer'].strip())
    geometry_pass = bool(spread >= .005 and errors.max() <= tolerance)
    q.update(check_count=len(checks), check_max_error_px=round(float(errors.max()),2),
             check_median_error_px=round(float(np.median(errors)),2), reviewer=str(data.get('reviewer','')),
             check_tolerance_px=round(tolerance,2), check_geometry_pass=geometry_pass,
             independently_reviewed_asserted=reviewed, valid=bool(reviewed and geometry_pass),
             reason=('Held-out point spread or residual failed' if not geometry_pass else
                     'Reviewer is user-asserted; held-out points do not validate other surfaces' if reviewed
                     else 'Provisional: independent human review has not been asserted'))
    return H, q


def component_mask(labels, value):
    """Retain all substantial disconnected regions and report discarded pixels."""
    raw=(labels==value).astype(np.uint8)
    count=int(raw.sum())
    if not count: return raw,0
    _,groups,stats,_=cv2.connectedComponentsWithStats(raw,8)
    sizes=stats[1:,cv2.CC_STAT_AREA]
    keep=np.flatnonzero(sizes>=max(20,int(sizes.max())*.02))+1
    return np.isin(groups,keep).astype(np.uint8),count


def local_displacement(reference, target, region):
    """Diagnostic local template search in aligned reference coordinates.

    A high score may match repeated background texture, so it does not alter a
    component decision or constitute a one-to-one instance assignment.
    """
    if not region.any(): return None
    x,y,w,h=cv2.boundingRect(region)
    if min(w,h)<8 or max(w,h)>512: return None
    radius=min(8,max(2,round(min(w,h)*.08)))
    height,width=reference.shape
    if x<radius or y<radius or x+w+radius>width or y+h+radius>height: return None
    template=reference[y:y+h,x:x+w]
    mask=(region[y:y+h,x:x+w]>0).astype(np.uint8)*255
    if np.count_nonzero(mask)<100 or np.std(template[mask>0])<5: return None
    search=target[y-radius:y+h+radius,x-radius:x+w+radius]
    scores=cv2.matchTemplate(search,template,cv2.TM_CCOEFF_NORMED,mask=mask)
    if not np.isfinite(scores).any(): return None
    safe=np.where(np.isfinite(scores),scores,-np.inf)
    iy,ix=np.unravel_index(np.argmax(safe),safe.shape)
    return int(ix-radius),int(iy-radius),float(safe[iy,ix])


def compare_components(cad, labels, entries, reference, target, H, cal_quality, photo_H, photo_quality,
                       present_ids=(), *, empty_examples=None, empty_masks=None, empty_errors=None, visible_ids=(), region_offsets=None,
                       automatic_visibility=False):
    """Compare projected stencils against asserted present and empty references.

    Empty examples are pre-aligned to the reference. A missing result requires
    both a distinct empty exemplar and a user assertion of target visibility.
    All thresholds are experimental; physical absence is not proven.
    """
    rh, rw = reference.shape[:2]
    projected_labels = cv2.warpPerspective(labels, H, (rw,rh), flags=cv2.INTER_NEAREST)
    offsets = region_offsets or {}
    original_labels = projected_labels.copy()
    conflicts = set()
    for value in offsets:
        projected_labels[original_labels == value] = 0
    for value, offset in offsets.items():
        dx,dy = offset
        shifted = cv2.warpAffine((original_labels == value).astype(np.uint8),np.float32([[1,0,dx],[0,1,dy]]),(rw,rh),flags=cv2.INTER_NEAREST)
        existing = projected_labels[shifted.astype(bool)]
        other = set(np.unique(existing).tolist()) - {0,value}
        if other:
            conflicts.add(value); conflicts.update(other)
        projected_labels[(shifted > 0) & (projected_labels == 0)] = value
    aligned = cv2.warpPerspective(target, np.linalg.inv(photo_H), (rw,rh)) if photo_H is not None else np.zeros_like(reference)
    valid_target = cv2.warpPerspective(np.ones(target.shape[:2],np.uint8), np.linalg.inv(photo_H), (rw,rh), flags=cv2.INTER_NEAREST) if photo_H is not None else np.zeros((rh,rw),np.uint8)
    ref_gray = cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY)
    target_gray = cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY)
    cad_overlay, out = cad.copy(), target.copy()
    rows = []
    for entry in entries:
        value = int(entry['StencilValue'])
        original,raw_count = component_mask(labels,value)
        retained = int(original.sum())
        cad_contours,_=cv2.findContours(original, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        boundary=np.concatenate([c.reshape(-1,2) for c in cad_contours],axis=0) if cad_contours else np.empty((0,2),np.float32)
        if len(boundary)>2048: boundary=boundary[::max(1,len(boundary)//2048)]
        if len(boundary):
            mapped=cv2.perspectiveTransform(boundary.astype(np.float32).reshape(-1,1,2),H).reshape(-1,2)
            if value in offsets: mapped+=np.asarray(offsets[value],dtype=np.float32)
            inside=(np.isfinite(mapped).all(axis=1) & (mapped[:,0]>=0) & (mapped[:,0]<rw) & (mapped[:,1]>=0) & (mapped[:,1]<rh))
            boundary_coverage=float(inside.mean())
        else: boundary_coverage=None
        region = cv2.warpPerspective(original, H, (rw,rh), flags=cv2.INTER_NEAREST)
        if value in offsets:
            dx,dy = offsets[value]
            region = cv2.warpAffine(region,np.float32([[1,0,dx],[0,1,dy]]),(rw,rh),flags=cv2.INTER_NEAREST)
        region &= (projected_labels == value).astype(np.uint8)
        count = int(region.sum())
        row = {'component':entry['Name'], 'stencil':value, 'status':'uncertain',
               'reason':'Insufficient verified evidence', 'reference_pixels':count,
               'cad_mapping':'user-attested held-out check' if cal_quality['valid'] else 'unverified',
               'photo_registration':'passed internal match checks' if photo_quality['valid'] else 'failed',
               'reference_present_asserted':value in present_ids,
               'target_visible_asserted':value in visible_ids,
               'raw_mask_pixels':raw_count, 'retained_mask_pixels':retained,
               'reference_boundary_coverage':round(boundary_coverage,4) if boundary_coverage is not None else None,
               'ssim':None, 'illumination_normalized_ssim':None, 'gradient_similarity':None,
               'edge_recall':None, 'changed_fraction':None, 'mean_abs_change':None, 'target_coverage':None,
               'local_shift_x':None, 'local_shift_y':None, 'local_shift_similarity':None,
               'empty_ssim':None, 'present_empty_ssim':None, 'context_ssim':None,
               'localization_error_estimate_px':None, 'reference_bbox_xywh':None}
        if not raw_count:
            row.update(status='not_observable', reason='No stencil pixels in supplied CAD view; physical visibility is unknown')
        if count:
            row['reference_bbox_xywh'] = ','.join(str(int(v)) for v in cv2.boundingRect(region))
        if raw_count and retained < raw_count*.5:
            row['reason'] = 'Fragmented stencil; coherent component geometry is not established'
        if count >= 100 and retained >= raw_count*.5 and photo_quality['valid']:
            row['target_coverage']=round(float(valid_target[region.astype(bool)].mean()),4)
            x,y,w,h = cv2.boundingRect(region)
            if min(w,h) >= 7 and row['target_coverage'] >= .98:
                displacement=local_displacement(ref_gray,target_gray,region)
                if displacement is not None:
                    dx,dy,score=displacement
                    row.update(local_shift_x=dx,local_shift_y=dy,local_shift_similarity=round(score,4))
                cal_error=cal_quality.get('check_max_error_px')
                photo_error=photo_quality.get('heldout_p90_reference_px')
                loc_error = float(cal_error)+float(photo_error) if cal_error is not None and photo_error is not None else None
                row['localization_error_estimate_px'] = round(loc_error,3) if loc_error is not None else None
                local_ok = (value not in conflicts and boundary_coverage is not None and boundary_coverage >= .99
                            and loc_error is not None and loc_error <= max(1.5,.10*min(w,h)))
                a = ref_gray[y:y+h,x:x+w]; b = target_gray[y:y+h,x:x+w]
                local = region[y:y+h,x:x+w].astype(bool)
                _, similarity = structural_similarity(a,b,data_range=255,full=True)
                diff = cv2.absdiff(a,b)
                clahe=cv2.createCLAHE(clipLimit=2.,tileGridSize=(8,8))
                _, normalized=structural_similarity(clahe.apply(a),clahe.apply(b),data_range=255,full=True)
                ax=cv2.Sobel(a,cv2.CV_32F,1,0); ay=cv2.Sobel(a,cv2.CV_32F,0,1)
                bx=cv2.Sobel(b,cv2.CV_32F,1,0); by=cv2.Sobel(b,cv2.CV_32F,0,1)
                ga=np.hypot(ax,ay)[local].astype(np.float64); gb=np.hypot(bx,by)[local].astype(np.float64)
                denom=np.linalg.norm(ga)*np.linalg.norm(gb)
                gradient=float(np.dot(ga,gb)/denom) if denom else None
                ae=(cv2.Canny(a,40,100)>0) & local; be=(cv2.Canny(b,40,100)>0)
                recall=float((distance_transform_edt(~be)[ae] <= 3).mean()) if ae.any() and be.any() else None
                row.update(ssim=round(float(similarity[local].mean()),4),
                           illumination_normalized_ssim=round(float(normalized[local].mean()),4),
                           gradient_similarity=round(gradient,4) if gradient is not None else None,
                           edge_recall=round(recall,4) if recall is not None else None,
                           changed_fraction=round(float((diff[local]>15).mean()),4),
                           mean_abs_change=round(float(diff[local].mean()),3))
                stable_visible = bool(automatic_visibility and row['ssim'] >= .95 and row['changed_fraction'] <= .05
                                      and row['gradient_similarity'] is not None and row['gradient_similarity'] >= .85
                                      and row['edge_recall'] is not None and row['edge_recall'] >= .7)
                # Verified empty exemplars plus explicit visibility are positive
                # evidence; a low positive-reference score alone is insufficient.
                empty = (empty_examples or {}).get(value)
                empty_coverage = (empty_masks or {}).get(value)
                empty_is_visible = empty_coverage is None or float(empty_coverage[region.astype(bool)].mean()) >= .98
                empty_error = (empty_errors or {}).get(value)
                empty_loc_ok = empty_error is not None and loc_error is not None and loc_error + empty_error <= max(1.5,.10*min(w,h))
                if (empty is not None and empty_is_visible and empty_loc_ok and cal_quality['valid'] and local_ok and value in present_ids
                        and value in visible_ids and count >= 400 and not np.array_equal(empty, aligned)):
                    empty_gray = cv2.cvtColor(empty, cv2.COLOR_BGR2GRAY)
                    e = empty_gray[y:y+h,x:x+w]
                    _, empty_target = structural_similarity(e,b,data_range=255,full=True)
                    _, empty_positive = structural_similarity(e,a,data_range=255,full=True)
                    # Inspect an expanded surrounding ring to detect gross scene
                    # changes or obstruction. It is not proof of visibility.
                    pad=max(8,round(max(w,h)*.25))
                    x0=max(0,x-pad); y0=max(0,y-pad); x1=min(rw,x+w+pad); y1=min(rh,y+h+pad)
                    ar=ref_gray[y0:y1,x0:x1]; br=target_gray[y0:y1,x0:x1]
                    rr=region[y0:y1,x0:x1].astype(bool)
                    outer=cv2.dilate(rr.astype(np.uint8),np.ones((19,19),np.uint8))>0
                    inner=cv2.dilate(rr.astype(np.uint8),np.ones((7,7),np.uint8))>0
                    ring=outer & ~inner
                    if min(ar.shape)>=7 and ring.any():
                        _,ctx=structural_similarity(ar,br,data_range=255,full=True)
                        row.update(empty_ssim=round(float(empty_target[local].mean()),4),
                                   present_empty_ssim=round(float(empty_positive[local].mean()),4),
                                   context_ssim=round(float(ctx[ring].mean()),4))
                if (row['empty_ssim'] is not None and row['empty_ssim'] >= .95
                        and row['present_empty_ssim'] <= .65 and row['context_ssim'] >= .9
                        and row['empty_ssim'] - row['ssim'] >= .2):
                    row.update(status='missing', reason='Experimental: matches user-supplied empty exemplar; visibility asserted by reviewer')
                elif cal_quality['valid'] and local_ok and value in present_ids and (value in visible_ids or stable_visible) and count >= 400 and retained >= raw_count*.9 and row['ssim'] >= .95 and row['changed_fraction'] <= .05:
                    row.update(status='present', reason=('Reviewed reference, stable local appearance and automatic edge visibility; review required'
                               if stable_visible and value not in visible_ids else 'User-asserted present reference and visible target with stable local appearance; review required'))
                elif row['changed_fraction'] > .05:
                    row['reason'] = ('Local appearance changed under unverified CAD mapping; missing, occlusion or image alteration cannot be distinguished'
                                     if not cal_quality['valid'] else
                                     'Local appearance changed; missing, occlusion or image alteration cannot be distinguished')
                elif not cal_quality['valid']:
                    row['reason'] = 'CAD-to-reference calibration unverified; local comparison is exploratory'
                elif not local_ok:
                    row['reason'] = 'Region overlap or estimated registration error is too large for this component'
                else:
                    row['reason'] = 'Reference presence or target visibility not asserted, or insufficient local agreement'
        if count and photo_H is not None:
            contours,_=cv2.findContours(region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            projected=[cv2.perspectiveTransform(c.astype(np.float32),photo_H).astype(np.int32) for c in contours]
            color={'present':(60,200,30),'missing':(40,40,240),'uncertain':(0,185,255)}[row['status']]
            cv2.drawContours(cad_overlay,cad_contours,-1,color,2)
            if row['status']=='missing': draw_dashed_contours(out,projected,color)
            else: cv2.drawContours(out,projected,-1,color,2)
        rows.append(row)
    label = ('REFERENCE PHOTO REGISTRATION FAILED - REVIEW ONLY' if not photo_quality['valid']
             else 'ASSISTED / REVIEW REQUIRED' if cal_quality['valid'] else 'UNVERIFIED CAD MAPPING - REVIEW ONLY')
    cv2.rectangle(out,(0,0),(min(out.shape[1]-1,1000),70),(0,0,0),-1)
    cv2.putText(out,label,(10,45),cv2.FONT_HERSHEY_SIMPLEX,1.1,(0,185,255),2,cv2.LINE_AA)
    return pd.DataFrame(rows), cad_overlay, out


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('cad','mask','mapping','reference','target','output'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--calibration', type=Path)
    parser.add_argument('--write-calibration-template', type=Path,
                        help='Create a new hash-bound JSON form for manual fitting, check points and review assertions')
    args=parser.parse_args()
    if args.write_calibration_template:
        template=calibration_template(args.cad,args.mask,args.mapping,args.reference,args.target)
        with args.write_calibration_template.open('x',encoding='utf-8') as file:
            json.dump(template,file,indent=2)
        print('Created empty calibration template:',args.write_calibration_template)
        return
    cad, labels, entries, reference = load_custom(args.cad,args.mask,args.mapping,args.reference)
    if args.target.stat().st_size > 50*1024*1024: raise ValueError('Target exceeds 50 MiB')
    target=load_photo_bytes(args.target.read_bytes())
    data=json.loads(args.calibration.read_text(encoding='utf-8-sig')) if args.calibration else None
    if data:
        for key,path in [('cad_sha256',args.cad),('mask_sha256',args.mask),('mapping_sha256',args.mapping),('reference_sha256',args.reference),('target_sha256',args.target)]:
            digest=file_hash(path)
            if data.get(key) != digest:
                raise ValueError(f'Calibration {key} does not match the selected input')
    H, cq=calibration(cad.shape,reference.shape,data)
    ref_mask=cv2.warpPerspective((labels>0).astype(np.uint8)*255,H,(reference.shape[1],reference.shape[0]),flags=cv2.INTER_NEAREST)
    P, pq, visual=photo_registration(reference,target,ref_mask)
    empty_examples={}; empty_masks={}; empty_errors={}
    if data:
        allowed={int(entry['StencilValue']) for entry in entries}
        for key in ('reference_present_ids','target_visible_ids'):
            values=data.get(key,[])
            if not isinstance(values,list) or any(type(value) is not int or value not in allowed for value in values) or len(set(values)) != len(values):
                raise ValueError(f'{key} must contain distinct known integer stencil IDs')
    if data and data.get('empty_examples'):
        if not cq['valid'] or not isinstance(data['empty_examples'],dict):
            raise ValueError('Empty examples require valid assisted calibration and an ID-to-path mapping')
        for key, exemplar in data['empty_examples'].items():
            if int(key) not in {int(entry['StencilValue']) for entry in entries}:
                raise ValueError(f'Unknown empty-reference stencil {key}')
            if not isinstance(exemplar,dict) or not isinstance(exemplar.get('path'),str) or not isinstance(exemplar.get('sha256'),str):
                raise ValueError(f'Empty-reference stencil {key} needs path and sha256')
            example_path=(args.calibration.parent / exemplar['path']).resolve()
            if file_hash(example_path) != exemplar['sha256']:
                raise ValueError(f'Empty-reference file hash mismatch for stencil {key}')
            if example_path.stat().st_size > 50*1024*1024: raise ValueError('Empty reference exceeds 50 MiB')
            empty=load_photo_bytes(example_path.read_bytes())
            if np.array_equal(empty,target): raise ValueError('An empty reference cannot be the target image')
            E, eq, _=photo_registration(reference,empty,ref_mask)
            if E is None or not eq['valid']: raise ValueError(f'Empty-reference registration failed for stencil {key}')
            empty_examples[int(key)]=cv2.warpPerspective(empty,np.linalg.inv(E),(reference.shape[1],reference.shape[0]))
            empty_masks[int(key)]=cv2.warpPerspective(np.ones(empty.shape[:2],np.uint8),np.linalg.inv(E),(reference.shape[1],reference.shape[0]),flags=cv2.INTER_NEAREST)
            empty_errors[int(key)]=eq['heldout_p90_reference_px']
    table, cad_view, out=compare_components(cad,labels,entries,reference,target,H,cq,P,pq,
                                            set(data.get('reference_present_ids',[])) if data else set(),
                                            empty_examples=empty_examples, empty_masks=empty_masks, empty_errors=empty_errors,
                                            visible_ids=set(data.get('target_visible_ids',[])) if data else set())
    args.output.mkdir(parents=True,exist_ok=True)
    table.to_csv(args.output/'components.csv',index=False)
    for name,image in [('cad.png',cad_view),('target.png',out),('photo_matches.png',visual)]:
        if image is not None and not cv2.imwrite(str(args.output/name),image): raise OSError(f'Cannot write {name}')
    if P is not None and pq['valid']:
        aligned_target=cv2.warpPerspective(target,np.linalg.inv(P),(reference.shape[1],reference.shape[0]))
        candidates=table[table.changed_fraction > .05].sort_values('changed_fraction',ascending=False).head(20)
        for _, row in candidates.iterrows():
            if not row.reference_bbox_xywh: continue
            x,y,w,h=(int(v) for v in row.reference_bbox_xywh.split(','))
            margin=max(10,round(max(w,h)*.2)); x0=max(0,x-margin); y0=max(0,y-margin)
            x1=min(reference.shape[1],x+w+margin); y1=min(reference.shape[0],y+h+margin)
            a=reference[y0:y1,x0:x1].copy(); b=aligned_target[y0:y1,x0:x1].copy()
            both=np.hstack((a,b)); scale=min(1.,1200/max(both.shape[:2])); both=cv2.resize(both,None,fx=scale,fy=scale)
            cv2.rectangle(both,(0,0),(min(both.shape[1]-1,800),35),(0,0,0),-1)
            cv2.putText(both,'REFERENCE / TARGET - REVIEW ONLY',(5,24),cv2.FONT_HERSHEY_SIMPLEX,.6,(0,185,255),1,cv2.LINE_AA)
            if not cv2.imwrite(str(args.output / f'candidate_{int(row.stencil)}.png'),both):
                raise OSError('Could not save candidate evidence')
    (args.output/'alignment.json').write_text(json.dumps({'cad_to_reference':cq,'reference_to_target':pq},indent=2),encoding='utf-8')
    print('CAD to reference:',cq,flush=True)
    print('Reference to target:',pq,flush=True)
    print('Statuses:',table.status.value_counts().to_dict(),flush=True)
    print('Top changes:',table.sort_values('changed_fraction',ascending=False).head(6)[['stencil','component','changed_fraction','ssim']].to_dict('records'),flush=True)


if __name__ == '__main__':
    main()
