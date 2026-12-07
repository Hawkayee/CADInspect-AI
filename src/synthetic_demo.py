"""Deterministic, generated example; no company images or claims of accuracy."""
import json
import cv2
import numpy as np


def _png(image):
    ok, encoded = cv2.imencode('.png', image)
    if not ok:
        raise ValueError('Could not encode synthetic image')
    return encoded.tobytes()


def synthetic_demo():
    """Build a controlled planar fixture with one deliberately empty site."""
    rng = np.random.default_rng(419)
    h, w = 360, 480
    noise = rng.integers(35, 210, (h, w), dtype=np.uint8)
    texture = cv2.GaussianBlur(noise, (3, 3), 0)
    reference = cv2.cvtColor(texture, cv2.COLOR_GRAY2BGR)
    cv2.rectangle(reference, (12, 12), (w-13, h-13), (35, 85, 115), 3)
    labels = np.zeros((h, w), np.uint8)
    sites = [(120, 110), (340, 110), (230, 250)]
    for index, (x, y) in enumerate(sites, 1):
        cv2.circle(labels, (x, y), 24, index, -1)
        cv2.circle(reference, (x, y), 22, (40, 170, 225), -1)
        cv2.circle(reference, (x, y), 18, (35, 50, 60), 3)
        cv2.line(reference, (x-12,y-12), (x+12,y+12), (230,230,230), 4)
        cv2.line(reference, (x+12,y-12), (x-12,y+12), (230,230,230), 4)
    target = reference.copy()
    empty = reference.copy()
    # The entire generated site is empty in both images; backgrounds differ
    # away from the component so the exemplar is a distinct image.
    cv2.circle(target, sites[1], 24, (90,90,90), -1)
    cv2.circle(empty, sites[1], 24, (90,90,90), -1)
    cv2.circle(empty, (32, 32), 4, (50,50,50), -1)
    mapping = {'components': [{'id':i, 'name':f'Synthetic fastener {i}'} for i in range(1,4)]}
    fit = [[15,15],[w-16,15],[w-16,h-16],[15,h-16],[240,180]]
    check = [[75,65],[405,65],[70,290]]
    pairs = lambda points: [{'cad':p,'real':p} for p in points]
    profile = {'calibration': {'fit':pairs(fit),'check':pairs(check),
                               'reviewer':'Synthetic known geometry', 'independent_reviewed':True},
               'regions': {str(i):{'dx':0,'dy':0,'reviewed':True,'present':True,
                                   'empty_reviewed':i==2} for i in range(1,4)}}
    files = {'cad':_png(reference),'mask':_png(labels),'mapping':json.dumps(mapping).encode(),
             'reference':_png(reference),'empty:2':_png(empty)}
    return files, profile, _png(target)
