"""Run a saved profile against photographs with no target-visibility assertions."""
import argparse
import json
from pathlib import Path
import cv2
import pandas as pd
from src.profiles import load_profile
from src.profile_engine import prepare_profile, inspect_profile


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--profile',required=True); p.add_argument('--profiles',type=Path,default=Path('profiles'))
    p.add_argument('--targets',type=Path,nargs='+',required=True); p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    profile,files=load_profile(args.profiles,args.profile); prepared=prepare_profile(profile,files)
    args.output.mkdir(parents=True,exist_ok=False); rows=[]
    for number,path in enumerate(args.targets,1):
        if path.stat().st_size > 50*1024*1024: raise ValueError(f'Image exceeds 50 MiB: {path}')
        result=inspect_profile(prepared,path.read_bytes())
        # Numeric prefixes prevent collisions and avoid trusting user filenames as paths.
        stem=f'{number:03d}'
        result['table'].to_csv(args.output/f'{stem}_components.csv',index=False)
        if not cv2.imwrite(str(args.output/f'{stem}_cad.png'),result['cad']): raise OSError('Cannot write CAD overlay')
        if not cv2.imwrite(str(args.output/f'{stem}_target.png'),result['real']): raise OSError('Cannot write target overlay')
        (args.output/f'{stem}_registration.json').write_text(json.dumps({'source':str(path),'calibration':prepared['quality'],'photo':result['quality']},indent=2),encoding='utf-8')
        rows.append(result['table'].assign(image=str(path)))
        print(path,result['quality'],result['table'].status.value_counts().to_dict(),flush=True)
    pd.concat(rows,ignore_index=True).to_csv(args.output/'batch.csv',index=False)


if __name__=='__main__': main()
