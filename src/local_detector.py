"""Experimental per-component inspection using local reference evidence.

Statuses describe image appearance only. They are not physical pass/fail or
an accuracy claim; boundaries and thresholds require independent review.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from src.component_local import component_regions, spatially_supported_fragments, multiscale_boundary_match, local_boundary_match, region_evidence
from src.inspection import draw_dashed_contours
from src.reference_inspection import local_displacement


def _bbox_contains(outer, inner):
    x,y,w,h=outer; a,b,c,d=inner
    intersection=max(0,min(x+w,a+c)-max(x,a))*max(0,min(y+h,b+d)-max(y,b))
    return c*d>0 and c*d*1.2<w*h<=c*d*8 and intersection/(c*d)>=.88


def _strong_match(match):
    if not match: return False
    return bool(match['edge_support']>=.50 and
                match['edge_support']-match['median_support']>=.18 and
                match['peak_gap']>=.04 and
                max(abs(match['dx']),abs(match['dy'])) < match['search_radius']-2 and
                len([p for p in match.get('proposal_probes',[]) if p.get('valid')])==4 and
                match.get('proposal_min_support') is not None and match['proposal_min_support']>=.50 and
                match.get('proposal_max_shift_px') is not None and
                # The boundary search may move by at most three percent of
                # the component width; final classifications must ALSO agree
                # across perturbed masks and an alternate initial proposal.
                match['proposal_max_shift_px']<=max(4.,.03*match['minimum_dimension_px']))


def _partial_nested(outer,inner):
    """A partly covered collar must contain the child's centre and overlap it."""
    x,y,w,h=outer; a,b,c,d=inner
    overlap=max(0,min(x+w,a+c)-max(x,a))*max(0,min(y+h,b+d)-max(y,b))
    return bool(c*d and c*d*1.2<w*h<=c*d*8 and x<=a+c/2<=x+w and y<=b+d/2<=y+h and overlap/(c*d)>=.70)


def build_local_model(labels, entries, reference, initial_H):
    """Generate independently evaluated local regions from a rough proposal."""
    rh,rw=reference.shape[:2]; model=[]
    for entry in entries:
        value=int(entry['StencilValue']); raw,groups,fragments=component_regions(labels,value)
        item={'id':value,'name':entry['Name'],'raw_pixels':int(raw.sum()),'fragments':len(fragments),
              'retained_fraction':0.,'cad_bbox':None,'ref_bbox':None,'match':None,
              'region':None,'anchor':None,'mapping':'unobservable'}
        if fragments:
            primary=fragments[0]
            retained=[fragment for fragment in fragments if fragment['pixels']>=max(20,primary['pixels']*.02)]
            count=sum(fragment['pixels'] for fragment in retained)
            item['retained_fraction']=count/item['raw_pixels']
            component=np.isin(groups,[fragment['label'] for fragment in retained]).astype(np.uint8)
            # For small broken silhouettes, group nearby original pixels but
            # do not fill the gaps or absorb widely scattered fragments.
            if count < 400 or item['retained_fraction'] < .90:
                supported, fraction = spatially_supported_fragments(raw)
                if fraction >= .90 and int(supported.sum()) >= 100:
                    component = supported
                    count = int(component.sum())
                    item['retained_fraction'] = fraction
            item['cad_bbox']=tuple(cv2.boundingRect(component)) if component.any() else tuple(cv2.boundingRect(raw))
            x,y,w,h=item['cad_bbox']
            # Candidates still require >=100 actual pixels, a usable extent,
            # strong independent contour evidence and proposal consistency.
            if count>=100 and min(w,h)>=12 and item['retained_fraction']>=.90:
                projected=cv2.warpPerspective(component,initial_H,(rw,rh),flags=cv2.INTER_NEAREST)
                item['region']=projected; item['ref_bbox']=tuple(cv2.boundingRect(projected))
                item['match']=multiscale_boundary_match(projected,reference)
                item['mapping']='local geometry ambiguous'
        model.append(item)
    anchors=[item for item in model if item['region'] is not None and _strong_match(item['match'])]
    anchor_ids={item['id'] for item in anchors}
    # Compare every component in the same proposal coordinate frame. Previously
    # anchor bboxes were translated in-place before later children were tested,
    # so association depended on JSON ordering and the initial proposal.
    proposal_bboxes={item['id']:item['ref_bbox'] for item in model}
    for item in model:
        if item['region'] is None: continue
        if item['id'] in anchor_ids:
            anchor=item
        else:
            possible=[candidate for candidate in anchors if _bbox_contains(proposal_bboxes[candidate['id']],proposal_bboxes[item['id']])]
            # Multiple spatially overlapping anchors with similar size are not
            # a reliable semantic assignment.
            possible.sort(key=lambda candidate:proposal_bboxes[candidate['id']][2]*proposal_bboxes[candidate['id']][3])
            if len(possible)>1:
                first=proposal_bboxes[possible[0]['id']]; second=proposal_bboxes[possible[1]['id']]
                if first[2]*first[3] > .8*second[2]*second[3]: possible=[]
            anchor=possible[0] if possible else None
            if anchor is None:
                # A washer can be partly hidden by its fastener, so its
                # visible bounding box may not fully enclose the fastener.
                # A looser association is permitted only with a unique parent
                # AND a separately stable child contour match nearby.
                nearby=[candidate for candidate in anchors if _partial_nested(proposal_bboxes[candidate['id']],proposal_bboxes[item['id']])]
                if len(nearby)==1:
                    candidate=nearby[0]; dx,dy=candidate['match']['dx'],candidate['match']['dy']
                    tentative=cv2.warpAffine(item['region'],np.float32([[1,0,dx],[0,1,dy]]),(rw,rh),flags=cv2.INTER_NEAREST)
                    child=local_boundary_match(tentative,reference,radius=25,probe_stability=True)
                    if child:
                        child['minimum_dimension_px']=min(item['ref_bbox'][2:])
                    if _strong_match(child):
                        item['child_match']=child
                        anchor=candidate
        if anchor is None: continue
        dx,dy=anchor['match']['dx'],anchor['match']['dy']
        if item.get('child_match'):
            dx+=item['child_match']['dx']; dy+=item['child_match']['dy']
        shifted=cv2.warpAffine(item['region'],np.float32([[1,0,dx],[0,1,dy]]),(rw,rh),flags=cv2.INTER_NEAREST)
        item['region']=shifted; item['anchor']=anchor['id']; item['ref_bbox']=tuple(cv2.boundingRect(shifted))
        item['mapping']=('direct local edge anchor' if item is anchor else
                         'partial nested anchor with independent child edge match' if item.get('child_match') else
                         'spatially nested local edge anchor')
    return model


def classify_appearance(evidence):
    """Return conservative provisional image states, not physical absence."""
    if not evidence: return 'uncertain','Insufficient local pixels'
    ref_shape=evidence['reference_shape_support']; gradient=evidence['gradient_similarity']
    template=evidence['template_similarity']; norm=evidence['normalized_ssim']
    if ref_shape<.45 or evidence['reference_std']<7 or evidence['reference_edge_pixels']<30:
        return 'uncertain','Reference shape or visual texture is insufficient'
    if (evidence['ssim']>=.96 and evidence['changed_fraction']<=.05 and gradient is not None and gradient>=.85
            and template is not None and template>=.92 and evidence['edge_recall']>=.75
            and evidence['target_shape_support']>=.35):
        return 'present','Provisional: stable local appearance and reference-aligned edges'
    if (evidence['ssim']<.82 and norm<.80 and evidence['changed_fraction']>=.40
            and evidence['edge_recall']<=.20 and gradient is not None and gradient<=.25
            and evidence['reference_std']>=10 and evidence['target_std']<=max(4.,evidence['reference_std']*.15)
            and evidence['target_shape_support']<=.10 and evidence['target_background_delta'] is not None
            and evidence['target_background_delta']<=8):
        return ('appearance_absent','Provisional: expected visual appearance is absent; '
                'editing, occlusion and physical absence are not distinguished')
    return 'uncertain','Appearance changed or evidence is ambiguous'


def _bounded_evidence(reference,target,region,*,angle=0.,scale=1.):
    """Measure a local mask without allocating full-resolution SSIM maps."""
    x,y,w,h=cv2.boundingRect(region)
    if not w or not h: return None
    pad=max(12,round(max(w,h)*.04))
    x0=max(0,x-pad); y0=max(0,y-pad); x1=min(region.shape[1],x+w+pad); y1=min(region.shape[0],y+h+pad)
    a=reference[y0:y1,x0:x1]; b=target[y0:y1,x0:x1]; mask=region[y0:y1,x0:x1]
    if angle or scale!=1.:
        matrix=cv2.getRotationMatrix2D((x-x0+w/2.,y-y0+h/2.),angle,scale)
        mask=cv2.warpAffine(mask,matrix,(x1-x0,y1-y0),flags=cv2.INTER_NEAREST)
    shrink=min(1.,700./max(mask.shape))
    if shrink<1.:
        size=(max(1,round(mask.shape[1]*shrink)),max(1,round(mask.shape[0]*shrink)))
        a=cv2.resize(a,size,interpolation=cv2.INTER_AREA)
        b=cv2.resize(b,size,interpolation=cv2.INTER_AREA)
        mask=cv2.resize(mask,size,interpolation=cv2.INTER_NEAREST)
    return region_evidence(a,b,mask)


def _appearance_stability(reference,target,region,expected):
    """Check classification under small local rotation and scale proposals."""
    states=[]
    for angle,scale in [(-1.,1.),(1.,1.),(0.,.99),(0.,1.01)]:
        evidence=_bounded_evidence(reference,target,region,angle=angle,scale=scale)
        states.append(classify_appearance(evidence)[0])
    return states,all(state==expected for state in states)


def prepare_proposals(cad,labels,entries,reference,initial_H):
    """Build original and independently perturbed mapping proposals once."""
    base=build_local_model(labels,entries,reference,initial_H)
    scale=np.diag([reference.shape[1]/cad.shape[1],reference.shape[0]/cad.shape[0],1.])
    x,y,w,h=cv2.boundingRect((labels>0).astype(np.uint8))
    points=np.float32([[[x,y],[x+w,y],[x+w,y+h],[x,y+h],[x+w/2,y+h/2]]])
    delta=np.linalg.norm(cv2.perspectiveTransform(points,initial_H)-cv2.perspectiveTransform(points,scale),axis=2)
    if np.isfinite(delta).all() and 1.<=float(delta.max())<=40.:
        alternate=scale; kind='size-based alternate proposal'
    else:
        alternate=np.float64([[1,0,8],[0,1,-8],[0,0,1]]) @ initial_H
        kind='translated alternate proposal (+8,-8 pixels)'
    other=build_local_model(labels,entries,reference,alternate)
    # When the size-based proposal is available, it must not replace the
    # translation probe: a size proposal may be close to the base while a
    # small translation finds a different repeated-part correspondence.
    if kind=='size-based alternate proposal':
        translated=np.float64([[1,0,8],[0,1,-8],[0,0,1]]) @ initial_H
        extra=build_local_model(labels,entries,reference,translated)
        # Probe the alternative neighbourhood too. Otherwise starting at H
        # and starting at the size proposal can pass different stability tests.
        translated_size=np.float64([[1,0,8],[0,1,-8],[0,0,1]]) @ scale
        extra_size=build_local_model(labels,entries,reference,translated_size)
        return base,other,kind,[(extra,'translated initial proposal (+8,-8 pixels)'),
                                (extra_size,'translated size-based proposal (+8,-8 pixels)')]
    return base,other,kind


def _region_iou(left,right):
    if left is None or right is None: return 0.
    lx,ly,lw,lh=cv2.boundingRect(left); rx,ry,rw,rh=cv2.boundingRect(right)
    x0=min(lx,rx); y0=min(ly,ry); x1=max(lx+lw,rx+rw); y1=max(ly+lh,ry+rh)
    a=left[y0:y1,x0:x1].astype(bool); b=right[y0:y1,x0:x1].astype(bool)
    union=np.count_nonzero(a|b)
    return float(np.count_nonzero(a&b)/union) if union else 0.


def inspect_local(cad, labels, entries, reference, target, initial_H, photo_H, photo_quality, *, proposals=None):
    """Inspect local candidates even if another component's global fit fails."""
    if photo_H is None or not photo_quality.get('valid'):
        raise ValueError('A valid reference-to-target registration is required')
    if not np.isfinite(photo_H).all() or abs(np.linalg.det(photo_H))<1e-12:
        raise ValueError('Invalid reference-to-target transform')
    if initial_H.shape!=(3,3) or not np.isfinite(initial_H).all() or abs(np.linalg.det(initial_H))<1e-12:
        raise ValueError('Invalid initial CAD-to-reference proposal')
    rh,rw=reference.shape[:2]; inv=np.linalg.inv(photo_H)
    aligned=cv2.warpPerspective(target,inv,(rw,rh))
    coverage=cv2.warpPerspective(np.ones(target.shape[:2],np.uint8),inv,(rw,rh),flags=cv2.INTER_NEAREST)
    reference_gray=cv2.cvtColor(reference,cv2.COLOR_BGR2GRAY)
    aligned_gray=cv2.cvtColor(aligned,cv2.COLOR_BGR2GRAY)
    prepared=proposals or prepare_proposals(cad,labels,entries,reference,initial_H)
    model,alternative,proposal_kind=prepared[:3]
    additional=prepared[3] if len(prepared)>3 else []
    by_id={item['id']:item for item in model}
    rows=[]
    for item in model:
        row={key:item[key] for key in ('id','name','raw_pixels','fragments','retained_fraction','cad_bbox','ref_bbox','anchor','mapping')}
        row.update(status='uncertain',reason='No locally supported component mapping',
                   physical_absence='not determined',visibility='not established',target_local_correction_applied=False)
        if item['raw_pixels']==0:
            row.update(status='not_observable',
                       reason='No stencil pixels in supplied CAD view; physical visibility is unknown',
                       visibility='no stencil pixels in supplied CAD view')
        match=item['match']
        anchor=by_id.get(item['anchor'])
        anchor_match=anchor['match'] if anchor else None
        child_match=item.get('child_match')
        row.update(local_edge_support=match['edge_support'] if match else None,
                   local_peak_gap=match['peak_gap'] if match else None,
                   mapping_probe_max_shift_px=match.get('proposal_max_shift_px') if match else None,
                   anchor_probe_max_shift_px=anchor_match.get('proposal_max_shift_px') if anchor_match else None,
                   child_probe_max_shift_px=child_match.get('proposal_max_shift_px') if child_match else None)
        region=item['region']
        if item['anchor'] is not None and region is not None and region.any():
            x,y,w,h=item['ref_bbox']; fraction=float(coverage[region.astype(bool)].mean())
            row['target_coverage']=fraction
            local_error=photo_quality.get('heldout_p90_reference_px')
            if fraction>=.99 and local_error is not None and local_error<=max(2.,.10*min(w,h)):
                ev=_bounded_evidence(reference,aligned,region)
                if ev:
                    row.update(ev)
                    row['status'],row['reason']=classify_appearance(ev)
                    if row['status']!='uncertain':
                        states,stable=_appearance_stability(reference,aligned,region,row['status'])
                        row['local_proposal_states']=','.join(states)
                        if not stable:
                            row.update(status='uncertain',reason='Classification changes under small local geometry perturbations')
                    shift=local_displacement(reference_gray,aligned_gray,region)
                    if shift:
                        dx,dy,score=shift
                        row.update(local_shift_x=dx,local_shift_y=dy,local_shift_similarity=score)
                        # Only stable matches may benefit from a bounded local
                        # correction. Never infer absence from the search.
                        if (row['status']=='uncertain' and score>=.98 and (dx or dy)
                                and max(abs(dx),abs(dy))<=5):
                            x0=max(0,x-12); y0=max(0,y-12); x1=min(rw,x+w+12); y1=min(rh,y+h+12)
                            correction=np.float32([[1,0,-dx],[0,1,-dy]])
                            target_crop=cv2.warpAffine(aligned[y0:y1,x0:x1],correction,(x1-x0,y1-y0))
                            shifted_coverage=cv2.warpAffine(coverage[y0:y1,x0:x1],correction,(x1-x0,y1-y0),flags=cv2.INTER_NEAREST)
                            crop_mask=region[y0:y1,x0:x1].astype(bool)
                            adjusted=region_evidence(reference[y0:y1,x0:x1],target_crop,crop_mask.astype(np.uint8))
                            if shifted_coverage[crop_mask].mean()>=.99 and adjusted and classify_appearance(adjusted)[0]=='present':
                                states,stable=_appearance_stability(reference[y0:y1,x0:x1],target_crop,crop_mask.astype(np.uint8),'present')
                                if stable:
                                    row.update(status='present',reason='Provisional: stable appearance after bounded local displacement search',
                                               shifted_ssim=adjusted['ssim'],target_local_correction_applied=True,
                                               local_proposal_states=','.join(states))
                    row['visibility']='stable appearance' if row['status']=='present' else 'not established'
        rows.append(row)
    for alt_model,alt_kind in [(alternative,proposal_kind),*additional]:
      alternatives={item['id']:item for item in alt_model}
      for item,row in zip(model,rows):
        if row['status'] in ('uncertain','not_observable'): continue
        other=alternatives[item['id']]
        overlap=_region_iou(item['region'],other['region'])
        row['alternate_proposal']=alt_kind
        row['proposal_region_iou']=overlap
        alt_status='uncertain'
        if other['anchor'] is not None and other['region'] is not None and other['region'].any():
            coverage_alt=float(coverage[other['region'].astype(bool)].mean())
            x,y,w,h=cv2.boundingRect(other['region'])
            local_error=photo_quality.get('heldout_p90_reference_px')
            eligible=coverage_alt>=.99 and local_error is not None and local_error<=max(2.,.10*min(w,h))
            r_alt,t_alt,m_alt=reference,aligned,other['region']
            if eligible and row['target_local_correction_applied']:
                x0=max(0,x-12); y0=max(0,y-12); x1=min(rw,x+w+12); y1=min(rh,y+h+12)
                correction=np.float32([[1,0,-row['local_shift_x']],[0,1,-row['local_shift_y']]])
                r_alt=reference[y0:y1,x0:x1]; m_alt=other['region'][y0:y1,x0:x1]
                t_alt=cv2.warpAffine(aligned[y0:y1,x0:x1],correction,(x1-x0,y1-y0))
                shifted=cv2.warpAffine(coverage[y0:y1,x0:x1],correction,(x1-x0,y1-y0),flags=cv2.INTER_NEAREST)
                eligible=float(shifted[m_alt.astype(bool)].mean())>=.99
            ev_alt=_bounded_evidence(r_alt,t_alt,m_alt) if eligible else None
            alt_status=classify_appearance(ev_alt)[0]
            if alt_status!='uncertain':
                _,stable=_appearance_stability(r_alt,t_alt,m_alt,alt_status)
                if not stable: alt_status='uncertain'
        row['alternate_status']=alt_status
        if alt_status!=row['status'] or overlap<.75:
            row.update(status='uncertain',reason='Classification or component location changes under an alternate initial proposal',
                       visibility='not established',target_local_correction_applied=False)
    table=pd.DataFrame(rows)
    # Draw uncertain components first so supported contours remain visible.
    cad_view=cad.copy(); target_view=target.copy()
    colors={'uncertain':(0,185,255),'present':(60,200,30),'appearance_absent':(40,40,240)}
    for status in ('uncertain','present','appearance_absent'):
        for item,row in zip(model,rows):
            if row['status']!=status: continue
            raw=(labels==item['id']).astype(np.uint8)
            contours,_=cv2.findContours(raw,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
            contours=[c for c in contours if len(c)>=3 and cv2.contourArea(c)>=5]
            cv2.drawContours(cad_view,contours,-1,colors[status],2)
            if item['region'] is not None and item['region'].any():
                contours,_=cv2.findContours(item['region'],cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
                if row['target_local_correction_applied']:
                    offset=np.array([[[row['local_shift_x'],row['local_shift_y']]]],dtype=np.float32)
                    contours=[c.astype(np.float32)+offset for c in contours]
                projected=[cv2.perspectiveTransform(c.astype(np.float32),photo_H).astype(np.int32) for c in contours]
                if status=='appearance_absent': draw_dashed_contours(target_view,projected,colors[status])
                else: cv2.drawContours(target_view,projected,-1,colors[status],2)
    message='PROVISIONAL LOCAL APPEARANCE - NOT PHYSICAL ABSENCE'
    cv2.rectangle(target_view,(0,0),(min(target_view.shape[1]-1,1250),70),(0,0,0),-1)
    cv2.putText(target_view,message,(10,45),cv2.FONT_HERSHEY_SIMPLEX,1.,(0,185,255),2,cv2.LINE_AA)
    return table,cad_view,target_view,model


def review_table(table):
    """Prepare blank reviewer fields without asserting a human decision."""
    review=table[['id','name','status','cad_bbox','ref_bbox','mapping','anchor','reason']].copy()
    review=review.rename(columns={'status':'unreviewed_algorithm_suggestion',
                                  'cad_bbox':'cad_bbox_xywh','ref_bbox':'reference_bbox_xywh'})
    review['reviewer_decision']=''
    review['reviewer_name']=''
    review['review_notes']=''
    return review


def main():
    import argparse
    from src.custom_input import load_custom, load_photo_bytes
    from src.reference_inspection import calibration, photo_registration, file_hash
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('cad','mask','mapping','reference','calibration','output'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--targets',type=Path,nargs='+',required=True)
    args=p.parse_args()
    data=json.loads(args.calibration.read_text(encoding='utf-8-sig'))
    if 'calibration' in data:
        profile=data
        for key,path in [('cad',args.cad),('mask',args.mask),('mapping',args.mapping),('reference',args.reference)]:
            if key in profile.get('files',{}) and profile['files'][key]!=file_hash(path): raise ValueError(f'{key} hash does not match input')
        data=profile['calibration']
    for field,path in [('cad_sha256',args.cad),('mask_sha256',args.mask),('mapping_sha256',args.mapping),('reference_sha256',args.reference)]:
        if field in data and data[field]!=file_hash(path): raise ValueError(f'{field} does not match input')
    cad,labels,entries,reference=load_custom(args.cad,args.mask,args.mapping,args.reference)
    H,cq=calibration(cad.shape,reference.shape,data)
    roi=cv2.warpPerspective((labels>0).astype(np.uint8)*255,H,(reference.shape[1],reference.shape[0]),flags=cv2.INTER_NEAREST)
    proposals=prepare_proposals(cad,labels,entries,reference,H)
    args.output.mkdir(parents=True,exist_ok=False)
    all_rows=[]
    for i,path in enumerate(args.targets,1):
        if path.stat().st_size > 50*1024*1024: raise ValueError(f'Image exceeds 50 MiB: {path}')
        target=load_photo_bytes(path.read_bytes())
        P,pq,_=photo_registration(reference,target,roi)
        table,cad_view,target_view,_=inspect_local(cad,labels,entries,reference,target,H,P,pq,proposals=proposals)
        table.to_csv(args.output/f'{i:03d}_components.csv',index=False)
        review_table(table).to_csv(args.output/f'{i:03d}_review.csv',index=False)
        for name,image in [('cad',cad_view),('target',target_view)]:
            if not cv2.imwrite(str(args.output/f'{i:03d}_{name}.png'),image): raise OSError('Cannot write overlay')
        (args.output/f'{i:03d}_registration.json').write_text(json.dumps({'source':str(path),'initial_calibration':cq,
            'cad_to_reference_proposal':H.tolist(),'photo':pq,'reference_to_target':P.tolist(),
            'alternate_proposal':proposals[2],
            'additional_alternate_proposals':[name for _,name in proposals[3]] if len(proposals)>3 else []},indent=2),encoding='utf-8')
        all_rows.append(table.assign(image=str(path)))
        print(str(path),table.status.value_counts().to_dict(),flush=True)
    pd.concat(all_rows,ignore_index=True).to_csv(args.output/'batch.csv',index=False)


if __name__=='__main__': main()
