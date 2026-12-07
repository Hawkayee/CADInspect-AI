"""Reusable application service for profile-based photo inspection."""
import cv2
import numpy as np
from src.custom_input import load_custom_bytes, load_photo_bytes
from src.profiles import digest
from src.reference_inspection import calibration, compare_components, photo_registration


def prepare_profile(profile, files):
    cad,labels,entries,reference=load_custom_bytes(files['cad'],files['mask'],files['mapping'],files['reference'])
    try:
        H,quality=calibration(cad.shape,reference.shape,profile['calibration'])
    except (ValueError,cv2.error) as exc:
        H=np.diag([reference.shape[1]/cad.shape[1],reference.shape[0]/cad.shape[0],1.])
        quality={'valid':False,'reason':str(exc)}
    reviewed={int(k) for k,v in profile['regions'].items() if v.get('reviewed') and v.get('present')}
    offsets={int(k):(v.get('dx',0),v.get('dy',0)) for k,v in profile['regions'].items() if v.get('reviewed')}
    roi=cv2.warpPerspective((labels>0).astype(np.uint8)*255,H,(reference.shape[1],reference.shape[0]),flags=cv2.INTER_NEAREST)
    empty={}; empty_masks={}; empty_errors={}; empty_hashes={}; empty_pixel_hashes={}; empty_status={}
    if quality['valid']:
        for key,setting in profile['regions'].items():
            if not (setting.get('reviewed') and setting.get('present') and setting.get('empty_reviewed')): continue
            content=files.get('empty:'+key)
            if content is None:
                empty_status[key]='Reviewed empty exemplar missing'; continue
            image=load_photo_bytes(content)
            E,eq,_=photo_registration(reference,image,roi)
            if E is None or not eq['valid']:
                empty_status[key]='Empty exemplar did not pass photo registration'; continue
            value=int(key); size=(reference.shape[1],reference.shape[0])
            empty[value]=cv2.warpPerspective(image,np.linalg.inv(E),size)
            empty_masks[value]=cv2.warpPerspective(np.ones(image.shape[:2],np.uint8),np.linalg.inv(E),size,flags=cv2.INTER_NEAREST)
            empty_errors[value]=eq['heldout_p90_reference_px']; empty_hashes[value]=digest(content)
            empty_pixel_hashes[value]=(image.shape,digest(image.tobytes()))
            empty_status[key]='Registered; experimental evidence only'
    return {'cad':cad,'labels':labels,'entries':entries,'reference':reference,'H':H,
            'quality':quality,'reviewed':reviewed,'offsets':offsets,'roi':roi,'empty':empty,
            'empty_masks':empty_masks,'empty_errors':empty_errors,'empty_hashes':empty_hashes,
            'empty_pixel_hashes':empty_pixel_hashes,'empty_status':empty_status,
            'assisted_regions':profile['regions'] if any('decision' in v for v in profile['regions'].values()) else None}


def inspect_profile(prepared, content, visible_ids=()):
    """Compare one photo; visible IDs are explicit operator assertions."""
    target=load_photo_bytes(content)
    P,pq,diagnostic=photo_registration(prepared['reference'],target,prepared['roi'])
    if prepared.get('assisted_regions') is not None:
        from src.assisted_mapping import inspect_assisted
        table,cad_view,real_view=inspect_assisted(prepared['cad'],prepared['labels'],prepared['entries'],
            prepared['reference'],target,P,pq,prepared['assisted_regions'])
        approved=any(v.get('decision')=='approved' and v.get('reviewed') is True and v.get('present') is True
                     for v in prepared['assisted_regions'].values())
        return {'table':table,'cad':cad_view,'real':real_view,'quality':pq,'diagnostic':diagnostic,
                'transform':P,'method':'operator-approved reference regions' if approved else 'unreviewed mapping; no component decisions'}
    if not prepared['quality']['valid'] and P is not None and pq['valid']:
        # The global proposal can be inaccurate on different surfaces. The
        # alternate path demands local edge support and marks every decision
        # provisional; it never equates appearance absence with physical loss.
        from src.local_detector import inspect_local
        table,cad_view,real_view,_=inspect_local(prepared['cad'],prepared['labels'],prepared['entries'],
            prepared['reference'],target,prepared['H'],P,pq)
        table=table.rename(columns={'id':'stencil','name':'component'})
        table['reference_bbox_xywh']=table['ref_bbox'].map(
            lambda box:','.join(str(int(v)) for v in box) if isinstance(box,tuple) else None)
        return {'table':table,'cad':cad_view,'real':real_view,'quality':pq,'diagnostic':diagnostic,
                'transform':P,'method':'provisional component-local evidence'}
    target_pixel_hash=(target.shape,digest(target.tobytes()))
    distinct={key:value for key,value in prepared['empty'].items()
              if prepared['empty_hashes'][key] != digest(content) and prepared['empty_pixel_hashes'][key] != target_pixel_hash}
    table,cad_view,real_view=compare_components(prepared['cad'],prepared['labels'],prepared['entries'],
        prepared['reference'],target,prepared['H'],prepared['quality'],P,pq,prepared['reviewed'],
        visible_ids=set(visible_ids),region_offsets=prepared['offsets'],empty_examples=distinct,
        empty_masks=prepared['empty_masks'],empty_errors=prepared['empty_errors'],automatic_visibility=True)
    return {'table':table,'cad':cad_view,'real':real_view,'quality':pq,'diagnostic':diagnostic,'transform':P,
            'method':'reviewed reference comparison'}
