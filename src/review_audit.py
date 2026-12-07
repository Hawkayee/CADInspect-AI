"""Create image-based component review sheets and summarize rejection causes."""
from __future__ import annotations

import argparse
import ast
import json
import textwrap
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont, ImageOps

from src.custom_input import load_custom, load_photo_bytes


def _box(value):
    if isinstance(value,(tuple,list)) and len(value)==4: return tuple(int(v) for v in value)
    if not isinstance(value,str): return None
    try:
        parsed=ast.literal_eval(value)
        return tuple(int(v) for v in parsed) if isinstance(parsed,(tuple,list)) and len(parsed)==4 else None
    except (ValueError,TypeError,SyntaxError): return None


def rejection_category(row):
    """Summarize the first observable rejection cause, not a ground-truth diagnosis."""
    if row['status']=='not_observable': return 'visibility: no stencil pixels'
    if row['status']!='uncertain': return 'classified appearance'
    if int(row['raw_pixels'])==0: return 'visibility: no stencil pixels'
    fraction=row.get('retained_fraction')
    if int(row['raw_pixels'])<400 or pd.isna(fraction) or float(fraction)<.90:
        return 'fragmentation or too few stencil pixels'
    reason=str(row.get('reason','')).lower()
    if 'proposal' in reason or 'perturbation' in reason: return 'mapping sensitivity'
    if 'no locally supported' in reason or 'mapping' in reason: return 'mapping ambiguity'
    if 'reference shape' in reason or 'visual texture' in reason: return 'insufficient reference evidence'
    if 'coverage' in reason or 'visibility' in reason: return 'visibility or field of view'
    return 'appearance or threshold failure'


def _transform_box(box,matrix):
    x,y,w,h=box
    points=np.float32([[[x,y],[x+w,y],[x+w,y+h],[x,y+h]]])
    projected=cv2.perspectiveTransform(points,np.asarray(matrix,dtype=np.float64))[0]
    if not np.isfinite(projected).all(): return None
    return cv2.boundingRect(projected)


def _crop(image,box):
    if not box: return None
    x,y,w,h=box
    if w<=0 or h<=0: return None
    pad=max(8,round(max(w,h)*.16))
    x0=max(0,x-pad); y0=max(0,y-pad); x1=min(image.shape[1],x+w+pad); y1=min(image.shape[0],y+h+pad)
    if x1<=x0 or y1<=y0: return None
    result=image[y0:y1,x0:x1].copy()
    cv2.rectangle(result,(max(0,x-x0),max(0,y-y0)),(min(x1-x0-1,x+w-x0),min(y1-y0-1,y+h-y0)),(0,185,255),2)
    return Image.fromarray(cv2.cvtColor(result,cv2.COLOR_BGR2RGB))


def create_sheets(table,cad,labels,reference,target,H,P,output,*,per_page=8):
    """Make legible pages with image-specific target crops and review reasons."""
    output=Path(output); output.mkdir(parents=True,exist_ok=False)
    font=ImageFont.load_default(size=15); small=ImageFont.load_default(size=13)
    paths=[]; width=1320; row_height=200; header_height=45
    for start in range(0,len(table),per_page):
        subset=table.iloc[start:start+per_page]
        page=Image.new('RGB',(width,header_height+row_height*len(subset)),(247,249,252))
        draw=ImageDraw.Draw(page)
        draw.text((12,12),'PROVISIONAL - boxes are proposals; no independent labels',font=font,fill=(24,38,58))
        for row_index,(_,row) in enumerate(subset.iterrows()):
            top=header_height+row_index*row_height; value=int(row['id'])
            draw.rectangle((5,top,width-6,top+row_height-5),fill='white',outline=(202,211,222))
            label=f"{value}  {row['name']}"; status=str(row['status'])
            color={'present':(0,130,70),'appearance_absent':(190,20,30),'uncertain':(171,100,0)}.get(status,(45,60,75))
            for j,line in enumerate(textwrap.wrap(label,30)[:2]): draw.text((12,top+8+j*18),line,font=font,fill=(25,38,54))
            draw.text((12,top+48),status,font=font,fill=color)
            category=rejection_category(row)
            for j,line in enumerate(textwrap.wrap(category,32)[:2]): draw.text((12,top+72+j*16),line,font=small,fill=(55,65,75))
            for j,line in enumerate(textwrap.wrap(str(row.get('reason','')),32)[:3]): draw.text((12,top+110+j*16),line,font=small,fill=(70,78,90))
            def number(key):
                value=row.get(key)
                return f'{float(value):.3f}' if value is not None and pd.notna(value) else '-'
            draw.text((12,top+162),f"pixels {int(row['raw_pixels'])}  edge {number('local_edge_support')}",font=small,fill=(55,65,75))
            draw.text((12,top+178),f"SSIM {number('ssim')}  shape {number('reference_shape_support')}",font=small,fill=(55,65,75))
            raw=(labels==value).astype(np.uint8)
            # Accepted candidate regions use the retained component bbox;
            # fragmented/unmapped masks still show their complete raw extent.
            cad_box=(_box(row.get('cad_bbox')) if str(row.get('mapping',''))!='unobservable' else None)
            if not cad_box and raw.any(): cad_box=cv2.boundingRect(raw)
            ref_box=_box(row.get('ref_bbox'))
            if ref_box is None and cad_box: ref_box=_transform_box(cad_box,H)
            target_box=_transform_box(ref_box,P) if ref_box else None
            for j,(title,image,box) in enumerate([('CAD',cad,cad_box),('Reference',reference,ref_box),('Target',target,target_box)]):
                left=305+j*335; draw.text((left,top+7),title,font=small,fill=(40,50,65))
                crop=_crop(image,box)
                if crop:
                    crop=ImageOps.contain(crop,(322,166))
                    page.paste(crop,(left,top+27))
                else:
                    draw.text((left,top+85),'No visible stencil / location',font=small,fill=(110,115,125))
        destination=output/f'review_{start//per_page+1:02d}.png'
        page.save(destination); paths.append(destination)
    return paths


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('cad','mask','mapping','reference','run','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    args=parser.parse_args()
    cad,labels,entries,reference=load_custom(args.cad,args.mask,args.mapping,args.reference)
    args.output.mkdir(parents=True,exist_ok=False)
    categories=[]
    for report in sorted(args.run.glob('*_components.csv')):
        prefix=report.name.split('_')[0]
        metadata=json.loads((args.run/f'{prefix}_registration.json').read_text(encoding='utf-8'))
        source=Path(metadata['source']); target=load_photo_bytes(source.read_bytes())
        table=pd.read_csv(report)
        table['rejection_category']=table.apply(rejection_category,axis=1)
        table.assign(image=str(source)).to_csv(args.output/f'{prefix}_categorized.csv',index=False)
        paths=create_sheets(table,cad,labels,reference,target,metadata['cad_to_reference_proposal'],
                            metadata['reference_to_target'],args.output/prefix)
        categories.append(table.assign(image=str(source)))
        print(source,'sheets:',len(paths),'uncertain:',int((table.status=='uncertain').sum()),flush=True)
    if not categories: raise ValueError('No component reports found')
    all_rows=pd.concat(categories,ignore_index=True)
    uncertain=all_rows[all_rows.status=='uncertain']
    print('Rejection categories:',uncertain.rejection_category.value_counts().to_dict(),flush=True)
    uncertain.groupby('rejection_category').size().rename('count').to_csv(args.output/'rejection_counts.csv')


if __name__=='__main__': main()
