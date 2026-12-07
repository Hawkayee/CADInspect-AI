"""Check whether separately loaded photos produce identical SIFT matches."""
import argparse
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cad',type=Path,required=True)
    parser.add_argument('--reference',type=Path,required=True)
    parser.add_argument('--targets',type=Path,nargs='+',required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    cad=cv2.imread(str(args.cad)); reference=cv2.imread(str(args.reference))
    if cad is None or reference is None: raise ValueError('Could not open CAD or reference')
    h,w=cad.shape[:2]; factor=min(1.,1500/max(h,w)); size=(round(w*factor),round(h*factor))
    sift=cv2.SIFT_create(nfeatures=5000,contrastThreshold=.015)
    keypoints,descriptors=sift.detectAndCompute(cv2.cvtColor(cv2.resize(cad,size),cv2.COLOR_BGR2GRAY),None)
    if descriptors is None: raise ValueError('CAD has no SIFT features')
    rows=[]
    for path in args.targets:
        image=cv2.imread(str(path))
        if image is None or image.shape != reference.shape: raise ValueError(f'Invalid photo dimensions: {path}')
        kp,desc=sift.detectAndCompute(cv2.cvtColor(cv2.resize(image,size),cv2.COLOR_BGR2GRAY),None)
        pairs=cv2.BFMatcher().knnMatch(descriptors,desc,k=2) if desc is not None else []
        good=[p[0] for p in pairs if len(p)==2 and p[0].distance < .75*p[1].distance]
        coordinates=[(round(keypoints[m.queryIdx].pt[0],2),round(keypoints[m.queryIdx].pt[1],2),
                      round(kp[m.trainIdx].pt[0],2),round(kp[m.trainIdx].pt[1],2)) for m in good]
        difference=np.any(reference!=image,axis=2).astype(np.uint8)
        rows.append({'file':str(path), 'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
                     'changed_pixels':int(difference.sum()),'changed_bbox_xywh':list(cv2.boundingRect(difference)),
                     'sift_matches':len(good),'match_coordinate_signature':hashlib.sha256(repr(coordinates).encode()).hexdigest()})
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(rows,indent=2),encoding='utf-8')
    for row in rows: print(row)


if __name__=='__main__': main()
