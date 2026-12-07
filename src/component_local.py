"""Component-level CAD/reference evidence, without a global-validity shortcut.

The initial transform proposes search windows only. Local edge agreement and
operator review are separate evidence; neither proves physical presence.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.ndimage import distance_transform_edt
from skimage.metrics import structural_similarity

from src.custom_input import load_custom, load_photo_bytes
from src.reference_inspection import calibration, photo_registration, file_hash


def component_regions(labels: np.ndarray, value: int):
    """Return every connected fragment and the original (unfiltered) mask."""
    raw = np.asarray(labels == value, dtype=np.uint8)
    count, groups, stats, _ = cv2.connectedComponentsWithStats(raw, 8)
    fragments = [{'label':i, 'x':int(stats[i,0]), 'y':int(stats[i,1]),
                  'width':int(stats[i,2]), 'height':int(stats[i,3]),
                  'pixels':int(stats[i,4])} for i in range(1,count)]
    fragments.sort(key=lambda item: item['pixels'], reverse=True)
    return raw, groups, fragments


def spatially_supported_fragments(raw: np.ndarray):
    """Group one-pixel gaps for analysis, retaining only original label pixels.

    Closing is used to identify spatially connected support; its added pixels
    never become part of the component mask. Dispersed fragments are rejected
    rather than assigned to whichever nearby part happens to match.
    """
    if raw.ndim != 2:
        raise ValueError('Expected a two-dimensional component mask')
    result = np.zeros(raw.shape, np.uint8)
    total = int(np.count_nonzero(raw))
    if not total:
        return result, 0.
    x, y, w, h = cv2.boundingRect(raw.astype(np.uint8))
    crop = (raw[y:y+h, x:x+w] != 0).astype(np.uint8)
    # Padding prevents the image-border behaviour of morphology from creating
    # artificial links around a tight bounding box.
    padded = cv2.copyMakeBorder(crop, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    support = cv2.morphologyEx(padded, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))[1:-1, 1:-1]
    _, groups, _, _ = cv2.connectedComponentsWithStats(support, 8)
    counts = np.bincount(groups[crop != 0].ravel())
    if len(counts) <= 1:
        return result, 0.
    counts[0] = 0
    best = int(np.argmax(counts))
    selected = (crop != 0) & (groups == best)
    fraction = float(selected.sum()) / total
    result[y:y+h, x:x+w] = selected.astype(np.uint8)
    return result, fraction


def local_boundary_match(region: np.ndarray, reference: np.ndarray, *, radius: int = 40, probe_stability: bool = False):
    """Search around a projected region for supported reference-photo edges.

    This generates a local candidate, not a verified semantic correspondence.
    Returned support and peak separation are diagnostic, not probabilities.
    """
    if region.dtype != np.uint8 or region.ndim != 2 or reference.shape[:2] != region.shape:
        raise ValueError('Region and reference image dimensions must match')
    if not region.any(): return None
    x,y,w,h = cv2.boundingRect(region)
    if min(w,h)<12 or max(w,h)>700 or not 1<=radius<=100: return None
    if x<radius or y<radius or x+w+radius>region.shape[1] or y+h+radius>region.shape[0]: return None
    patch = region[y:y+h,x:x+w]
    contours,_ = cv2.findContours(patch,cv2.RETR_LIST,cv2.CHAIN_APPROX_NONE)
    boundary=np.zeros_like(patch)
    cv2.drawContours(boundary,contours,-1,1,1)
    if int(boundary.sum())<30: return None
    photo=reference[y-radius:y+h+radius,x-radius:x+w+radius]
    gray=cv2.cvtColor(photo,cv2.COLOR_BGR2GRAY)
    edges=cv2.Canny(gray,35,90)
    if not edges.any(): return None
    distance=cv2.distanceTransform((edges==0).astype(np.uint8),cv2.DIST_L2,3)
    support=np.exp(-np.square(distance/3.)).astype(np.float32)
    scores=cv2.matchTemplate(support,boundary.astype(np.float32),cv2.TM_CCORR)/float(boundary.sum())
    iy,ix=np.unravel_index(np.argmax(scores),scores.shape)
    best=float(scores[iy,ix]); baseline=float(np.median(scores))
    # Exclude a neighbourhood around the best peak to measure ambiguity.
    alternatives=scores.copy(); alternatives[max(0,iy-8):iy+9,max(0,ix-8):ix+9]=-1
    other=float(alternatives.max())
    result={'dx':int(ix-radius),'dy':int(iy-radius),'edge_support':best,
            'median_support':baseline,'peak_gap':best-other,'center_support':float(scores[radius,radius]),
            'search_radius':radius,'edge_pixels':int(boundary.sum())}
    if probe_stability:
        probes=[]
        # Pad the contour before rotating/scaling it. Rotating inside its tight
        # bounding box clips valid edge pixels, especially on solid panels.
        padding=min(radius//2,max(2,int(np.ceil(max(w,h)*.012))))
        padded=cv2.copyMakeBorder(boundary,padding,padding,padding,padding,cv2.BORDER_CONSTANT,value=0)
        ph,pw=padded.shape
        search_center=radius-padding
        # Perturb the projected component itself, not the target. This tests
        # small local changes in the initial geometric proposal.
        for angle,scale in [(-1.,1.),(1.,1.),(0.,.99),(0.,1.01)]:
            matrix=cv2.getRotationMatrix2D(((pw-1)/2.,(ph-1)/2.),angle,scale)
            altered=cv2.warpAffine(padded,matrix,(pw,ph),flags=cv2.INTER_NEAREST)
            pixels=int(altered.sum())
            if pixels<.85*int(boundary.sum()):
                probes.append({'angle':angle,'scale':scale,'valid':False}); continue
            trial=cv2.matchTemplate(support,altered.astype(np.float32),cv2.TM_CCORR)/pixels
            ty,tx=np.unravel_index(np.argmax(trial),trial.shape)
            probes.append({'angle':angle,'scale':scale,'valid':True,'dx':int(tx-search_center),
                           'dy':int(ty-search_center),'edge_support':float(trial[ty,tx])})
        valid=[probe for probe in probes if probe['valid']]
        result['proposal_probes']=probes
        result['proposal_max_shift_px']=max((float(np.hypot(p['dx']-result['dx'],p['dy']-result['dy'])) for p in valid),default=None)
        result['proposal_min_support']=min((p['edge_support'] for p in valid),default=None)
    return result


def multiscale_boundary_match(region: np.ndarray, reference: np.ndarray, *, radius: int = 40):
    """Score a component at bounded working resolution and probe proposal jitter."""
    if not region.any(): return None
    _,_,w,h=cv2.boundingRect(region)
    scale=min(1.,600./max(w,h))
    if scale<1.:
        size=(max(1,round(region.shape[1]*scale)),max(1,round(region.shape[0]*scale)))
        sample=cv2.resize(region,size,interpolation=cv2.INTER_NEAREST)
        photo=cv2.resize(reference,size,interpolation=cv2.INTER_AREA)
    else:
        sample,photo=region,reference
    working_radius=max(9,round(radius*scale))
    result=local_boundary_match(sample,photo,radius=working_radius,probe_stability=True)
    if result is None: return None
    result['working_scale']=scale
    result['minimum_dimension_px']=min(w,h)
    for key in ('dx','dy','search_radius'):
        result[key]=round(result[key]/scale,3)
    if result.get('proposal_max_shift_px') is not None:
        result['proposal_max_shift_px']/=scale
    return result


def region_evidence(reference: np.ndarray, target: np.ndarray, region: np.ndarray):
    """Calculate independent appearance, edge, shape and local-context evidence."""
    if not region.any(): return None
    x,y,w,h=cv2.boundingRect(region)
    if min(w,h)<7: return None
    a=cv2.cvtColor(reference[y:y+h,x:x+w],cv2.COLOR_BGR2GRAY)
    b=cv2.cvtColor(target[y:y+h,x:x+w],cv2.COLOR_BGR2GRAY)
    mask=region[y:y+h,x:x+w].astype(bool)
    if mask.sum()<100: return None
    score,sm=structural_similarity(a,b,data_range=255,full=True)
    clahe=cv2.createCLAHE(clipLimit=2,tileGridSize=(8,8))
    _,nm=structural_similarity(clahe.apply(a),clahe.apply(b),data_range=255,full=True)
    difference=cv2.absdiff(a,b)
    ga=np.hypot(cv2.Sobel(a,cv2.CV_32F,1,0),cv2.Sobel(a,cv2.CV_32F,0,1))[mask].astype(np.float64)
    gb=np.hypot(cv2.Sobel(b,cv2.CV_32F,1,0),cv2.Sobel(b,cv2.CV_32F,0,1))[mask].astype(np.float64)
    denominator=np.linalg.norm(ga)*np.linalg.norm(gb)
    gradient=(float(np.dot(ga,gb)/denominator) if denominator else
              0. if np.linalg.norm(ga)>0 and np.linalg.norm(gb)==0 else None)
    ae=(cv2.Canny(a,40,100)>0)&mask; be=(cv2.Canny(b,40,100)>0)&mask
    recall=float((distance_transform_edt(~be)[ae]<=3).mean()) if ae.any() and be.any() else 0.
    aa=a[mask].astype(np.float32); bb=b[mask].astype(np.float32)
    aa-=aa.mean(); bb-=bb.mean()
    den=float(np.linalg.norm(aa)*np.linalg.norm(bb))
    corr=float(np.dot(aa,bb)/den) if den else None
    # Evaluate contours with surrounding pixels included. Cropping exactly to
    # the mask's bounding box discarded its outer contrast edge, especially for
    # large solid panels, and made valid boundaries appear unsupported.
    sx0=max(0,x-6); sy0=max(0,y-6); sx1=min(region.shape[1],x+w+6); sy1=min(region.shape[0],y+h+6)
    shape_mask=region[sy0:sy1,sx0:sx1].astype(np.uint8)
    contour=np.zeros_like(shape_mask,dtype=np.uint8)
    contours,_=cv2.findContours(shape_mask,cv2.RETR_LIST,cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(contour,contours,-1,1,1)
    shape_reference=cv2.cvtColor(reference[sy0:sy1,sx0:sx1],cv2.COLOR_BGR2GRAY)
    shape_target=cv2.cvtColor(target[sy0:sy1,sx0:sx1],cv2.COLOR_BGR2GRAY)
    ref_edges=cv2.Canny(shape_reference,35,90)>0; target_edges=cv2.Canny(shape_target,35,90)>0
    ref_shape=float((distance_transform_edt(~ref_edges)[contour>0]<=3).mean()) if ref_edges.any() else 0.
    target_shape=float((distance_transform_edt(~target_edges)[contour>0]<=3).mean()) if target_edges.any() else 0.
    pad=max(12,round(max(w,h)*.20)); x0=max(0,x-pad); y0=max(0,y-pad)
    x1=min(reference.shape[1],x+w+pad); y1=min(reference.shape[0],y+h+pad)
    larger=region[y0:y1,x0:x1].astype(np.uint8)
    outer=cv2.dilate(larger,np.ones((21,21),np.uint8))>0
    inner=cv2.dilate(larger,np.ones((7,7),np.uint8))>0
    ring=outer & ~inner
    ar=cv2.cvtColor(reference[y0:y1,x0:x1],cv2.COLOR_BGR2GRAY)
    br=cv2.cvtColor(target[y0:y1,x0:x1],cv2.COLOR_BGR2GRAY)
    _,ctx=structural_similarity(ar,br,data_range=255,full=True)
    return {'ssim':float(sm[mask].mean()),'normalized_ssim':float(nm[mask].mean()),
            'changed_fraction':float((difference[mask]>15).mean()),'gradient_similarity':gradient,
            'template_similarity':corr,'edge_recall':recall,'reference_shape_support':ref_shape,
            'target_shape_support':target_shape,'reference_std':float(a[mask].std()),
            'target_std':float(b[mask].std()),'reference_edge_pixels':int(ae.sum()),
            'target_edge_pixels':int(be.sum()),'context_ssim':float(ctx[ring].mean()) if ring.any() else None,
            'target_background_delta':abs(float(np.median(b[mask]))-float(np.median(br[ring]))) if ring.any() else None}


def inspect_candidates(cad, labels, entries, reference, target, initial_H, photo_H, output):
    """Extract original masks and create a crop for every compact candidate."""
    from src.local_detector import build_local_model
    output=Path(output); output.mkdir(parents=True,exist_ok=False)
    aligned=cv2.warpPerspective(target,np.linalg.inv(photo_H),(reference.shape[1],reference.shape[0]))
    model={item['id']:item for item in build_local_model(labels,entries,reference,initial_H)}
    rows=[]
    for entry in entries:
        value=int(entry['StencilValue']); raw,groups,fragments=component_regions(labels,value)
        total=int(raw.sum()); row={'id':value,'name':entry['Name'],'mask_pixels':total,
            'fragment_count':len(fragments),'largest_pixels':fragments[0]['pixels'] if fragments else 0,
            'raw_bbox':','.join(map(str,cv2.boundingRect(raw))) if total else '',
            'dominant_bbox':'','retained_fraction':None,'local_match':None}
        if not fragments:
            row['mapping']='no visible stencil'; rows.append(row); continue
        folder=output/f'{value:03d}'; folder.mkdir()
        x,y,w,h=cv2.boundingRect(raw)
        if not cv2.imwrite(str(folder/'all_fragments_mask.png'),raw[y:y+h,x:x+w]*255): raise OSError('Cannot write mask')
        (folder/'fragments.json').write_text(json.dumps({'full_mask_bbox':[x,y,w,h],'fragments':fragments},indent=2),encoding='utf-8')
        primary=fragments[0]
        selected=[f['label'] for f in fragments if f['pixels']>=max(20,primary['pixels']*.02)]
        dominant=np.isin(groups,selected).astype(np.uint8)
        x,y,w,h=cv2.boundingRect(dominant)
        row['dominant_bbox']=f'{x},{y},{w},{h}'
        row['retained_fraction']=round(int(dominant.sum())/total,4)
        if primary['pixels']<100 or min(w,h)<8 or max(w,h)>700:
            # These pixels may be separate visible surfaces or raster noise.
            # Keep the full mask and provide bounded, explicitly unverified
            # overviews rather than pretending a dominant region is reliable.
            ax,ay,aw,ah=cv2.boundingRect(raw)
            local_cad=cad[ay:ay+ah,ax:ax+aw].copy()
            local_mask=raw[ay:ay+ah,ax:ax+aw]
            projected_raw=cv2.warpPerspective(raw,initial_H,(reference.shape[1],reference.shape[0]),flags=cv2.INTER_NEAREST)
            rx,ry,rw,rh=cv2.boundingRect(projected_raw)
            views=[('cad.png',local_cad,local_mask)]
            if rw and rh:
                views.extend([('reference.png',reference[ry:ry+rh,rx:rx+rw].copy(),projected_raw[ry:ry+rh,rx:rx+rw]),
                              ('target.png',aligned[ry:ry+rh,rx:rx+rw].copy(),projected_raw[ry:ry+rh,rx:rx+rw])])
            for name,image,mask in views:
                scale=min(1.,1200/max(image.shape[:2]))
                if scale<1:
                    size=(max(1,round(image.shape[1]*scale)),max(1,round(image.shape[0]*scale)))
                    image=cv2.resize(image,size,interpolation=cv2.INTER_AREA)
                    mask=cv2.resize(mask,size,interpolation=cv2.INTER_NEAREST)
                contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(image,contours,-1,(0,185,255),1)
                if not cv2.imwrite(str(folder/name),image): raise OSError(f'Cannot write {name}')
            row['mapping']='fragmented or large region: review'; rows.append(row); continue
        projected=cv2.warpPerspective(dominant,initial_H,(reference.shape[1],reference.shape[0]),flags=cv2.INTER_NEAREST)
        local=model[value]
        match=local['match']
        row['local_match']=json.dumps(match) if match else None
        row['mapping']=local['mapping']+'; unreviewed'
        row['anchor']=local['anchor']
        px,py,pw,ph=cv2.boundingRect(projected)
        if not pw or not ph: rows.append(row); continue
        region=local['region'] if local['region'] is not None else projected
        evidence=region_evidence(reference,aligned,region)
        if evidence: row.update({key:round(value,4) if isinstance(value,float) else value for key,value in evidence.items()})
        px,py,pw,ph=cv2.boundingRect(region)
        pad=max(30,round(max(pw,ph)*.3)); x0=max(0,px-pad); y0=max(0,py-pad)
        x1=min(reference.shape[1],px+pw+pad); y1=min(reference.shape[0],py+ph+pad)
        first=reference[y0:y1,x0:x1].copy(); second=aligned[y0:y1,x0:x1].copy()
        contours,_=cv2.findContours(region[y0:y1,x0:x1],cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(first,contours,-1,(0,185,255),2); cv2.drawContours(second,contours,-1,(0,185,255),2)
        pad_c=max(20,round(max(w,h)*.3)); cx0=max(0,x-pad_c); cy0=max(0,y-pad_c); cx1=min(cad.shape[1],x+w+pad_c); cy1=min(cad.shape[0],y+h+pad_c)
        cad_crop=cad[cy0:cy1,cx0:cx1].copy(); contours,_=cv2.findContours(dominant[cy0:cy1,cx0:cx1],cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(cad_crop,contours,-1,(0,185,255),2)
        for name,image in [('cad.png',cad_crop),('reference.png',first),('target.png',second)]:
            if not cv2.imwrite(str(folder/name),image): raise OSError(f'Cannot write {name}')
        rows.append(row)
    table=pd.DataFrame(rows); table.to_csv(output/'candidates.csv',index=False)
    return table


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('cad','mask','mapping','reference','target','calibration','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    args=parser.parse_args()
    cad,labels,entries,reference=load_custom(args.cad,args.mask,args.mapping,args.reference)
    if args.target.stat().st_size > 50*1024*1024: raise ValueError('Target exceeds 50 MiB')
    target=load_photo_bytes(args.target.read_bytes())
    calibration_data=json.loads(args.calibration.read_text(encoding='utf-8-sig'))
    if 'calibration' in calibration_data:
        profile=calibration_data
        for key,path in [('cad',args.cad),('mask',args.mask),('mapping',args.mapping),('reference',args.reference)]:
            if key in profile.get('files',{}) and profile['files'][key]!=file_hash(path): raise ValueError(f'{key} hash does not match input')
        calibration_data=profile['calibration']
    for field,path in [('cad_sha256',args.cad),('mask_sha256',args.mask),('mapping_sha256',args.mapping),('reference_sha256',args.reference)]:
        if field in calibration_data and calibration_data[field]!=file_hash(path): raise ValueError(f'{field} does not match input')
    H,cq=calibration(cad.shape,reference.shape,calibration_data)
    roi=cv2.warpPerspective((labels>0).astype(np.uint8)*255,H,(reference.shape[1],reference.shape[0]),flags=cv2.INTER_NEAREST)
    P,pq,_=photo_registration(reference,target,roi)
    if P is None or not pq['valid']: raise ValueError('Reference-to-target registration failed')
    table=inspect_candidates(cad,labels,entries,reference,target,H,P,args.output)
    print('Global initialization:',cq,flush=True)
    print('Photo registration:',pq,flush=True)
    print('Components:',len(table),'compact local candidates:',int(table.local_match.notna().sum()),flush=True)


if __name__=='__main__': main()
