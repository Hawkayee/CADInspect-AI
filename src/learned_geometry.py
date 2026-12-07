"""Summarize learned matches with an internal held-out split, not ground truth."""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--matches',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    data=json.loads(args.matches.read_text(encoding='utf-8'))
    cad=cv2.imread(data['cad']); target=cv2.imread(data['target'])
    if cad is None or target is None: raise ValueError('Could not open input images')
    items=data['matches']
    src=np.array([m['cad_xy_normalized'] for m in items],np.float32)*[cad.shape[1],cad.shape[0]]
    dst=np.array([m['photo_xy_normalized'] for m in items],np.float32)*[target.shape[1],target.shape[0]]
    split=np.arange(len(src))%2==0
    if split.sum()<4 or (~split).sum()<4: raise ValueError('Insufficient matches for fit and holdout')
    # Coarse patch-based threshold: diagnostic only, not an acceptance gate.
    cv2.setRNGSeed(27)
    H,inliers=cv2.findHomography(src[split],dst[split],cv2.RANSAC,180.)
    if H is None: raise ValueError('Could not fit exploratory geometry')
    predicted=cv2.perspectiveTransform(src[~split].astype(np.float32).reshape(-1,1,2),H).reshape(-1,2)
    error=np.linalg.norm(predicted-dst[~split],axis=1)
    result={'fit_matches':int(split.sum()),'fit_inliers':int(inliers.sum()),'heldout_matches':len(error),
            'heldout_median_px':round(float(np.median(error)),3), 'heldout_within_30px':int((error<30).sum()),
            'heldout_max_px':round(float(error.max()),3), 'validated':False,
            'warning':'Patch matches and split are algorithm-generated, not independent human landmarks.'}
    args.output.write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(result)


if __name__=='__main__': main()
