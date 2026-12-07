"""Operator-approved reference regions and conservative appearance inspection."""
from __future__ import annotations

import cv2
import numpy as np
import pandas as pd

from src.component_local import region_evidence
from src.inspection import draw_dashed_contours
from src.local_detector import _bounded_evidence, _appearance_stability, classify_appearance


def validate_box(box, shape):
    """Validate an original-reference-pixel rectangle and return integer xywh."""
    if not isinstance(box, (tuple, list)) or len(box)!=4 or any(type(v) is not int for v in box):
        raise ValueError('A reference region must contain four integer coordinates')
    x,y,w,h=box
    if x<0 or y<0 or w<7 or h<7 or x+w>shape[1] or y+h>shape[0]:
        raise ValueError('Reference region must be inside the image and at least 7 by 7 pixels')
    return (x,y,w,h)


def proposed_region(labels, value, matrix, ref_shape):
    """Return a suggestion only; it is never treated as an operator decision."""
    raw=(labels==value).astype(np.uint8)
    if not raw.any(): return None
    _,groups,stats,_=cv2.connectedComponentsWithStats(raw,8)
    largest=1+int(np.argmax(stats[1:,cv2.CC_STAT_AREA]))
    # Small scattered stencil fragments do not justify a component location.
    if stats[largest,cv2.CC_STAT_AREA] < max(20,raw.sum()*.5): return None
    component=(groups==largest).astype(np.uint8)
    region=cv2.warpPerspective(component,matrix,(ref_shape[1],ref_shape[0]),flags=cv2.INTER_NEAREST)
    if not region.any(): return None
    return tuple(int(v) for v in cv2.boundingRect(region))


def _reference_region(labels, value, box, shape):
    """Map a coherent original silhouette into the reviewed rectangle.

    Otherwise use the user's rectangle as a comparison window, never as a
    reconstructed CAD mask.  Callers record which form was used.
    """
    raw=(labels==value).astype(np.uint8);count=int(raw.sum())
    _,groups,stats,_=cv2.connectedComponentsWithStats(raw,8)
    largest=1+int(np.argmax(stats[1:,cv2.CC_STAT_AREA]))
    x,y,w,h=box
    if stats[largest,cv2.CC_STAT_AREA]>=.85*count:
        sx,sy,sw,sh,_=(int(v) for v in stats[largest])
        original=(groups[sy:sy+sh,sx:sx+sw]==largest).astype(np.uint8)
        resized=cv2.resize(original,(w,h),interpolation=cv2.INTER_NEAREST)
        region=np.zeros(shape[:2],np.uint8);region[y:y+h,x:x+w]=resized
        return region,'reviewed rectangle with original CAD silhouette'
    region=np.zeros(shape[:2],np.uint8);region[y:y+h,x:x+w]=1
    return region,'reviewed comparison rectangle; CAD silhouette fragmented'


def inspect_assisted(cad,labels,entries,reference,target,photo_H,quality,regions):
    """Inspect explicitly approved regions; skipped/unreviewed stay uncertain."""
    valid=bool(photo_H is not None and quality.get('valid') and
               np.isfinite(photo_H).all() and abs(np.linalg.det(photo_H))>1e-12)
    h,w=reference.shape[:2]
    aligned=cv2.warpPerspective(target,np.linalg.inv(photo_H),(w,h)) if valid else None
    coverage=cv2.warpPerspective(np.ones(target.shape[:2],np.uint8),np.linalg.inv(photo_H),(w,h),flags=cv2.INTER_NEAREST) if valid else None
    cad_view=cad.copy();target_view=target.copy();rows=[]
    colors={'present':(60,200,30),'appearance_absent':(40,40,240),'uncertain':(0,185,255)}
    for entry in entries:
        value=int(entry['StencilValue']);raw=(labels==value).astype(np.uint8);pixels=int(raw.sum())
        setting=regions.get(str(value),{})
        row={'component':entry['Name'],'stencil':value,'status':'uncertain',
             'reason':'Component mapping has not been approved by the operator',
             'mapping_review':setting.get('decision','unreviewed'), 'physical_absence':'not determined',
             'visibility':'not established','raw_mask_pixels':pixels,'reference_bbox_xywh':None,
             'region_kind':None,'ssim':None,'edge_recall':None,'reference_shape_support':None,
             'target_shape_support':None,'target_coverage':None}
        if not pixels:
            row.update(status='not_observable',reason='No stencil pixels in supplied CAD view; physical visibility is unknown')
        elif setting.get('decision')=='approved' and setting.get('reviewed') is True and setting.get('present') is True:
            box=validate_box(setting.get('reference_box'),reference.shape)
            row['reference_bbox_xywh']=','.join(str(v) for v in box)
            region,kind=_reference_region(labels,value,box,reference.shape);row['region_kind']=kind
            if not valid:
                row['reason']='Reference-to-target registration failed; review required'
            elif not region.any():
                row['reason']='Insufficient pixels in approved reference region'
            else:
                fraction=float(coverage[region.astype(bool)].mean());row['target_coverage']=fraction
                x,y,rw,rh=box;error=quality.get('heldout_p90_reference_px')
                if fraction<.99 or error is None or error>max(2.,.10*min(rw,rh)):
                    row['reason']='Target coverage or registration precision is insufficient for this component'
                else:
                    evidence=_bounded_evidence(reference,aligned,region)
                    if evidence:
                        row.update(evidence);row['status'],row['reason']=classify_appearance(evidence)
                        if row['status']=='appearance_absent' and (evidence.get('context_ssim') is None or evidence['context_ssim']<.85):
                            row.update(status='uncertain',reason='Mounting-region appearance is not stable enough to assess absence')
                        if row['status']!='uncertain':
                            states,stable=_appearance_stability(reference,aligned,region,row['status'])
                            row['local_proposal_states']=','.join(states)
                            if not stable:
                                row.update(status='uncertain',reason='Appearance decision changes under small region variations')
                            else:
                                row['reason']='Operator-approved reference region; '+row['reason']
                        if row['status']=='present':row['visibility']='stable reference appearance'
                    else: row['reason']='Insufficient local visual evidence in approved reference region'
            if valid:
                x,y,rw,rh=box
                polygon=np.float32([[[x,y],[x+rw,y],[x+rw,y+rh],[x,y+rh]]])
                projected=cv2.perspectiveTransform(polygon,photo_H).astype(np.int32)
                if row['status']=='appearance_absent': draw_dashed_contours(target_view,list(projected),colors[row['status']])
                else: cv2.polylines(target_view,list(projected),True,colors[row['status']],3)
        elif setting.get('decision') in ('skipped','rejected'):
            row['reason']='Operator '+setting['decision']+' this mapping; no component decision'
        if pixels:
            contours,_=cv2.findContours(raw,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
            contours=[c for c in contours if len(c)>=3 and cv2.contourArea(c)>=5]
            cv2.drawContours(cad_view,contours,-1,colors[row['status']],2)
        rows.append(row)
    cv2.rectangle(target_view,(0,0),(min(target_view.shape[1]-1,1200),60),(0,0,0),-1)
    approved=any(v.get('decision')=='approved' and v.get('reviewed') is True and v.get('present') is True for v in regions.values())
    message='OPERATOR MAPPING - APPEARANCE ONLY' if approved else 'UNREVIEWED - NO COMPONENT DECISIONS'
    cv2.putText(target_view,message,(10,40),cv2.FONT_HERSHEY_SIMPLEX,1.,(0,185,255),2,cv2.LINE_AA)
    return pd.DataFrame(rows),cad_view,target_view
