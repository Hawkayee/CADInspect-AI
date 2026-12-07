"""Write a private batch of inspections using explicitly reviewed mappings."""
from __future__ import annotations

import json
from pathlib import Path
import cv2
import pandas as pd

from src.profile_engine import inspect_profile, prepare_profile


def run_reviewed_batch(profile,files,targets,output):
    prepared=prepare_profile(profile,files)
    regions=profile['regions']
    decisions=[regions.get(str(e['StencilValue']),{}).get('decision') for e in prepared['entries']]
    if not decisions or any(d not in ('approved','rejected','skipped') for d in decisions):
        raise ValueError('Review or skip every component before running the batch')
    if 'approved' not in decisions:
        raise ValueError('Approve at least one component before running the batch')
    from src.assisted_mapping import validate_box
    for entry,decision in zip(prepared['entries'],decisions):
        if decision!='approved': continue
        value=int(entry['StencilValue']);setting=regions[str(value)]
        if setting.get('reviewed') is not True or setting.get('present') is not True or not (prepared['labels']==value).any():
            raise ValueError(f'Component {value} does not have a valid operator approval')
        validate_box(setting.get('reference_box'),prepared['reference'].shape)
    paths=[Path(p) for p in targets]
    if not paths: raise ValueError('No target photographs were selected')
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    results=[]
    for index,path in enumerate(paths,1):
        result=inspect_profile(prepared,path.read_bytes())
        stem=f'{index:03d}'
        result['table'].to_csv(output/f'{stem}_components.csv',index=False)
        for suffix,image in [('cad',result['cad']),('target',result['real'])]:
            if not cv2.imwrite(str(output/f'{stem}_{suffix}.png'),image):
                raise OSError('Could not write annotated image')
        payload={'source':str(path),'method':result['method'],'calibration':prepared['quality'],
                 'photo_registration':result['quality'],
                 'components':json.loads(result['table'].to_json(orient='records'))}
        (output/f'{stem}_report.json').write_text(json.dumps(payload,indent=2,allow_nan=False),encoding='utf-8')
        results.append(result['table'].assign(image=str(path)))
    table=pd.concat(results,ignore_index=True)
    table.to_csv(output/'batch.csv',index=False)
    return table
