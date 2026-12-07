"""Isolated full-photo CAD-boundary retrieval experiment.

The outputs are proposals, not component identities or confidence scores.
Direct contour search does not use CAD/photo registration. The separate
reference-photo search starts from the supplied provisional baseline boxes.
"""
from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont, ImageOps
from scipy.optimize import linear_sum_assignment

from src.component_local import component_regions
from src.custom_input import load_custom, load_photo_bytes


def templates(cad, labels, entries, folder):
    """Extract original-resolution masks and coherent geometry proposals."""
    folder.mkdir(parents=True, exist_ok=True)
    items=[]
    image_area=labels.size
    for e in entries:
        ident=int(e['StencilValue'])
        raw,groups,fragments=component_regions(labels,ident)
        count=int(raw.sum())
        item={'id':ident,'name':e['Name'],'raw_pixels':count,'fragments':len(fragments),
              'bbox':None,'coherence':0.,'group':'no stencil' if count==0 else 'fragmented',
              'searchable':False,'mask':None}
        if not count:
            items.append(item); continue
        x,y,w,h=cv2.boundingRect(raw)
        path=folder/f'{ident:03d}'
        path.mkdir(exist_ok=True)
        cv2.imwrite(str(path/'cad.png'),cad[y:y+h,x:x+w])
        cv2.imwrite(str(path/'mask.png'),raw[y:y+h,x:x+w]*255)
        p=fragments[0]
        x,y,w,h=p['x'],p['y'],p['width'],p['height']
        item.update(bbox=(x,y,w,h),coherence=p['pixels']/count)
        # A largest-fragment template is useful only when it represents the ID;
        # disconnected pixels remain intact in the exported original mask.
        if item['coherence']>=.85 and p['pixels']>=100 and min(w,h)>=20:
            mask=(groups[y:y+h,x:x+w]==p['label']).astype(np.uint8)
            ratio=w/h
            fraction=p['pixels']/image_area
            group=('large structure' if fraction>.03 else
                   'compact' if .65<=ratio<=1.55 else 'elongated')
            item.update(mask=mask,group=group,searchable=group=='compact')
            cv2.imwrite(str(path/'search_mask.png'),mask*255)
        items.append(item)
    return items


def edge_support(photo, max_dimension=1400):
    scale=min(1.,max_dimension/max(photo.shape[:2]))
    image=cv2.resize(photo,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA) if scale<1 else photo
    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    edges=cv2.Canny(gray,35,90)
    distance=cv2.distanceTransform((edges==0).astype(np.uint8),cv2.DIST_L2,3)
    support=np.exp(-np.square(distance/2.)).astype(np.float32)
    return support,scale


def segment_assembly(photo, work_shape):
    """Propose a large interior color region; not component segmentation."""
    scale=min(1.,700/max(photo.shape[:2]))
    image=cv2.resize(photo,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA) if scale<1 else photo
    lab=cv2.cvtColor(image,cv2.COLOR_BGR2LAB);h,w=lab.shape[:2]
    cv2.setRNGSeed(7)
    _,classes,_=cv2.kmeans(lab.reshape(-1,3).astype(np.float32),8,None,
                           (cv2.TERM_CRITERIA_EPS+cv2.TERM_CRITERIA_MAX_ITER,40,.2),2,cv2.KMEANS_PP_CENTERS)
    classes=classes.reshape(h,w);best=None
    for k in range(8):
        mask=cv2.morphologyEx((classes==k).astype(np.uint8),cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))
        n,groups,stats,_=cv2.connectedComponentsWithStats(mask,8)
        for i in range(1,n):
            x,y,bw,bh,area=stats[i]
            if x<=0 or y<=0 or x+bw>=w or y+bh>=h or area<.02*w*h: continue
            if best is None or area>best[0]: best=(area,(groups==i).astype(np.uint8))
    if best is None: return None
    contours,_=cv2.findContours(best[1],cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    hull=cv2.convexHull(np.concatenate(contours))
    proposal=np.zeros((h,w),np.uint8);cv2.fillConvexPoly(proposal,hull,1)
    size=(work_shape[1],work_shape[0])
    return (cv2.resize(proposal,size,interpolation=cv2.INTER_NEAREST),
            cv2.resize(best[1],size,interpolation=cv2.INTER_NEAREST))


def retrieve(mask, cad_shape, support, work_scale, *, max_peaks=4, allowed=None, surface=None):
    """Retrieve separate full-image peaks across scale; scores are edge support."""
    expected=work_scale
    # Relative image sizes provide a size range, not a location proposal.
    all_peaks=[]
    for factor in (.75,1.,1.25):
        width=max(1,round(mask.shape[1]*expected*factor)); height=max(1,round(mask.shape[0]*expected*factor))
        if min(width,height)<8 or height>=support.shape[0] or width>=support.shape[1]: continue
        sampled=cv2.resize(mask,(width,height),interpolation=cv2.INTER_NEAREST)
        # Pad with background so a solid mask touching its crop edge still
        # has a boundary; OpenCV's default morphology border suppresses it.
        padded=cv2.copyMakeBorder(sampled,1,1,1,1,cv2.BORDER_CONSTANT,value=0)
        boundary=cv2.morphologyEx(padded,cv2.MORPH_GRADIENT,np.ones((3,3),np.uint8))[1:-1,1:-1]>0
        edge=boundary.astype(np.float32); pixels=float(edge.sum())
        if pixels<20: continue
        scores=cv2.matchTemplate(support,edge,cv2.TM_CCORR)/pixels
        if allowed is not None:
            # Apply the foreground proposal to candidate centres; the mask is
            # generated from the photograph and is independent of CAD mapping.
            valid=allowed[height//2:height//2+scores.shape[0],width//2:width//2+scores.shape[1]]
            scores[valid==0]=-1
        if surface is not None:
            # Require a surrounding patch of the proposed surface, not only
            # a centre inside its convex hull (which may cover background).
            fraction=cv2.boxFilter(surface.astype(np.float32),-1,(2*width+1,2*height+1),normalize=True)
            context=fraction[height//2:height//2+scores.shape[0],width//2:width//2+scores.shape[1]]
            scores[context<.55]=-1
        # NMS is local to this scale. A later pass removes cross-scale overlaps.
        for _ in range(max_peaks):
            _,score,_,(x,y)=cv2.minMaxLoc(scores)
            if score<0: break
            all_peaks.append({'box':(x/work_scale,y/work_scale,width/work_scale,height/work_scale),
                              'score':float(score),'relative_scale':factor})
            rx=max(3,width//2); ry=max(3,height//2)
            scores[max(0,y-ry):min(scores.shape[0],y+ry+1),max(0,x-rx):min(scores.shape[1],x+rx+1)]=-1
    selected=[]
    for peak in sorted(all_peaks,key=lambda p:p['score'],reverse=True):
        x,y,w,h=peak['box'];cx=x+w/2;cy=y+h/2
        if any(np.hypot(cx-(p['box'][0]+p['box'][2]/2),cy-(p['box'][1]+p['box'][3]/2))<.45*min(w,h) for p in selected): continue
        selected.append(peak)
        if len(selected)==max_peaks: break
    return selected


def assign_candidates(results, field='candidates', prefix=''):
    """One-to-one assignment within each geometry group, with unmatched slots.

    Assignment proposes a correspondence; it does not establish identity.
    """
    for group in {row['group'] for row in results if row[field]}:
        rows=[r for r in results if r['group']==group and r[field]]
        slots=[]
        for row in rows:
            for c in row[field]:
                x,y,w,h=c['box']; center=np.array([x+w/2,y+h/2])
                if not any(np.linalg.norm(center-s['center'])<.4*min(w,h,s['size']) for s in slots):
                    slots.append({'center':center,'size':min(w,h)})
        cost=np.full((len(rows),len(slots)+len(rows)),1.0)
        for i,row in enumerate(rows):
            cost[i,len(slots)+i]=0.6
            for candidate in row[field]:
                x,y,w,h=candidate['box']; center=np.array([x+w/2,y+h/2])
                j=int(np.argmin([np.linalg.norm(center-s['center']) for s in slots]))
                cost[i,j]=min(cost[i,j],1-candidate['score'])
        ri,ci=linear_sum_assignment(cost)
        for i,j in zip(ri,ci):
            rows[i][prefix+'assignment_slot']=int(j) if j<len(slots) else None
            if j<len(slots):
                center=slots[j]['center']
                rows[i][prefix+'assigned']=min(rows[i][field],key=lambda c:np.linalg.norm(
                    center-np.array([c['box'][0]+c['box'][2]/2,c['box'][1]+c['box'][3]/2])))


def reference_retrieve(reference,target,box,*,max_dimension=1400):
    """Search a provisional reference crop across the target photograph."""
    if box is None: return []
    x,y,w,h=(int(v) for v in box)
    if w<10 or h<10 or x<0 or y<0 or x+w>reference.shape[1] or y+h>reference.shape[0]: return []
    scale=min(1.,max_dimension/max(target.shape[:2]))
    gray=cv2.cvtColor(cv2.resize(target,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2GRAY)
    patch=cv2.cvtColor(reference[y:y+h,x:x+w],cv2.COLOR_BGR2GRAY)
    if float(patch.std())<5: return []
    peaks=[]
    for factor in (.9,1.,1.1):
        width=max(8,round(w*scale*factor));height=max(8,round(h*scale*factor))
        if width>=gray.shape[1] or height>=gray.shape[0]: continue
        template=cv2.resize(patch,(width,height),interpolation=cv2.INTER_AREA)
        scores=cv2.matchTemplate(gray,template,cv2.TM_CCOEFF_NORMED)
        for _ in range(3):
            _,score,_,(px,py)=cv2.minMaxLoc(scores)
            peaks.append({'box':(px/scale,py/scale,width/scale,height/scale),'score':float(score),'relative_scale':factor})
            rx=max(3,width//2);ry=max(3,height//2)
            scores[max(0,py-ry):min(scores.shape[0],py+ry+1),max(0,px-rx):min(scores.shape[1],px+rx+1)]=-1
    selected=[]
    for peak in sorted(peaks,key=lambda v:v['score'],reverse=True):
        x,y,w,h=peak['box'];center=np.array([x+w/2,y+h/2])
        if any(np.linalg.norm(center-np.array([p['box'][0]+p['box'][2]/2,p['box'][1]+p['box'][3]/2]))<.45*min(w,h) for p in selected):continue
        selected.append(peak)
        if len(selected)==3:break
    return selected


def segment_candidate(target,box):
    """Rect-initialized GrabCut proposal; never assigns semantic identity."""
    x,y,w,h=(int(round(z)) for z in box)
    pad=max(5,int(.25*max(w,h)));x0=max(0,x-pad);y0=max(0,y-pad)
    x1=min(target.shape[1],x+w+pad);y1=min(target.shape[0],y+h+pad)
    crop=target[y0:y1,x0:x1]
    if min(crop.shape[:2])<10:return None
    rect=(max(1,x-x0),max(1,y-y0),min(w,crop.shape[1]-2),min(h,crop.shape[0]-2))
    if rect[2]<2 or rect[3]<2 or rect[0]+rect[2]>=crop.shape[1] or rect[1]+rect[3]>=crop.shape[0]:return None
    mask=np.zeros(crop.shape[:2],np.uint8)
    try:
        cv2.grabCut(crop,mask,rect,None,None,3,cv2.GC_INIT_WITH_RECT)
    except cv2.error:return None
    return crop,((mask==cv2.GC_FGD)|(mask==cv2.GC_PR_FGD)).astype(np.uint8)


def _crop(image,box):
    if box is None: return None
    x,y,w,h=(int(round(z)) for z in box); pad=max(5,int(max(w,h)*.15))
    x0=max(0,x-pad);y0=max(0,y-pad);x1=min(image.shape[1],x+w+pad);y1=min(image.shape[0],y+h+pad)
    if x1<=x0 or y1<=y0:return None
    return Image.fromarray(cv2.cvtColor(image[y0:y1,x0:x1],cv2.COLOR_BGR2RGB))


def evidence_sheet(items,cad,reference,target,baseline,out,*,page_size=6):
    font=ImageFont.load_default(size=15);small=ImageFont.load_default(size=13)
    for offset in range(0,len(items),page_size):
        subset=items[offset:offset+page_size]; image=Image.new('RGB',(2255,50+220*len(subset)),'white');d=ImageDraw.Draw(image)
        d.text((10,8),'DIRECT SEARCH PROPOSALS: no ground truth; baseline reference crop is provisional',font=font,fill=(25,35,45))
        for i,item in enumerate(subset):
            y=50+i*220; d.rectangle((4,y,2249,y+215),outline=(190,198,205))
            scores=item['candidates']; top=scores[0] if scores else None
            segmented=item['segmented_candidates']; seg=segmented[0] if segmented else None
            reference_matches=item['reference_candidates']; refmatch=reference_matches[0] if reference_matches else None
            d.text((12,y+8),f"ID {item['id']} {item['group']}",font=font,fill=(25,35,45))
            d.text((12,y+30),f"status: {item['status']}",font=small,fill=(130,80,0))
            d.text((12,y+50),f"pixels: {item['raw_pixels']} coherence: {item['coherence']:.2f}",font=small,fill=(35,45,55))
            if top:
                d.text((12,y+70),f"edge support: {top['score']:.3f}",font=small,fill=(35,45,55))
                gap=top['score']-scores[1]['score'] if len(scores)>1 else 0
                d.text((12,y+90),f"peak gap: {gap:.3f} (not confidence)",font=small,fill=(35,45,55))
            record=baseline.get(item['id'])
            refbox=record.get('reference_box') if record else None
            for col,(label,source,box) in enumerate([('CAD component',cad,item['bbox']),('Baseline-proposed reference',reference,refbox),
                                                      ('Full-photo top candidate',target,top['box'] if top else None),
                                                      ('Foreground-limited candidate',target,seg['box'] if seg else None),
                                                      ('Reference-photo search',target,refmatch['box'] if refmatch else None)]):
                x=360+col*375;d.text((x,y+5),label,font=small,fill=(35,45,55));crop=_crop(source,box)
                if crop:
                    crop=ImageOps.contain(crop,(355,180));image.paste(crop,(x,y+27))
                else:d.text((x,y+90),'No usable location',font=small,fill=(100,100,100))
        image.save(out/f'review_{offset//page_size+1:02d}.png')


def inspect(cad,labels,entries,reference,targets,baseline_dir,output,limit=None):
    output.mkdir(parents=True,exist_ok=False)
    models=templates(cad,labels,entries,output/'templates')
    searchable=[m for m in models if m['searchable']]
    if limit is not None: searchable=searchable[:limit]
    searchable_ids={m['id'] for m in searchable}
    all_rows=[]
    for index,(name,target) in enumerate(targets,1):
        support,scale=edge_support(target); rows=[]
        segmentation=segment_assembly(target,support.shape)
        foreground,surface=segmentation if segmentation is not None else (None,None)
        baseline={}
        if baseline_dir:
            source=baseline_dir/f'{index:03d}_components.csv'
            for r in pd.read_csv(source).to_dict('records'):
                try: box=ast.literal_eval(r['ref_bbox']) if isinstance(r['ref_bbox'],str) else None
                except (ValueError,SyntaxError): box=None
                baseline[int(r['id'])]={'reference_box':box,'status':r['status']}
        for item in models:
            row={k:v for k,v in item.items() if k!='mask'}
            row['candidates']=retrieve(item['mask'],cad.shape,support,scale) if item['id'] in searchable_ids else []
            row['segmented_candidates']=retrieve(item['mask'],cad.shape,support,scale,allowed=foreground,surface=surface) if item['id'] in searchable_ids and foreground is not None else []
            reference_box=baseline.get(item['id'],{}).get('reference_box')
            row['reference_candidates']=reference_retrieve(reference,target,reference_box) if item['id'] in searchable_ids else []
            row['status']='not_observable' if not item['raw_pixels'] else 'uncertain'
            row['reason']=('No stencil pixels' if not item['raw_pixels'] else
                           'Direct candidates do not establish component identity' if row['candidates'] else
                           'No coherent compact template searched')
            rows.append(row)
        assign_candidates(rows)
        assign_candidates(rows,field='segmented_candidates',prefix='segmented_')
        out=output/f'{index:03d}';out.mkdir()
        if foreground is not None:
            preview=cv2.resize(target,(support.shape[1],support.shape[0]),interpolation=cv2.INTER_AREA)
            preview[surface>0]=(preview[surface>0]*.55+np.array([0,100,0])).clip(0,255).astype(np.uint8)
            cv2.imwrite(str(out/'assembly_proposal.png'),preview)
        for row in rows:
            if row['reference_candidates']:
                segmented=segment_candidate(target,row['reference_candidates'][0]['box'])
                if segmented:
                    crop,mask=segmented
                    cv2.imwrite(str(out/f"{row['id']:03d}_reference_grabcut_mask.png"),mask*255)
        (out/'results.json').write_text(json.dumps({'source':name,'components':rows},indent=2),encoding='utf-8')
        flat=[]
        for r in rows:
            top=r['candidates'][0] if r['candidates'] else None
            seg=r['segmented_candidates'][0] if r['segmented_candidates'] else None
            ref=r['reference_candidates'][0] if r['reference_candidates'] else None
            flat.append({'image':name,'id':r['id'],'name':r['name'],'group':r['group'],'status':r['status'],
                         'raw_pixels':r['raw_pixels'],'coherence':r['coherence'],'candidate_count':len(r['candidates']),
                         'top_score':top['score'] if top else None,'top_box':top['box'] if top else None,
                         'segmented_top_score':seg['score'] if seg else None,'segmented_top_box':seg['box'] if seg else None,
                         'reference_score':ref['score'] if ref else None,'reference_box':ref['box'] if ref else None,
                         'peak_gap':top['score']-r['candidates'][1]['score'] if len(r['candidates'])>1 else None,
                         'baseline_status':baseline.get(r['id'],{}).get('status'),'reason':r['reason']})
        pd.DataFrame(flat).to_csv(out/'results.csv',index=False)
        all_rows.extend(flat)
        evidence_sheet(rows,cad,reference,target,baseline,out)
        print(name,'searched',sum(bool(r['candidates']) for r in rows),'states',pd.Series([r['status'] for r in rows]).value_counts().to_dict(),flush=True)
    pd.DataFrame(all_rows).to_csv(output/'batch.csv',index=False)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('cad','mask','mapping','reference','output'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--targets',type=Path,nargs='+',required=True)
    p.add_argument('--baseline-dir',type=Path)
    p.add_argument('--limit',type=int)
    args=p.parse_args()
    cad,labels,entries,reference=load_custom(args.cad,args.mask,args.mapping,args.reference)
    photos=[(str(path),load_photo_bytes(path.read_bytes())) for path in args.targets]
    inspect(cad,labels,entries,reference,photos,args.baseline_dir,args.output,args.limit)


if __name__=='__main__':main()
