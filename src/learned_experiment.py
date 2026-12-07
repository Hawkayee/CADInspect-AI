"""Experimental DINOv2 dense matching; not used by the inspection engine.

Requires separate torch and transformers installations and a downloaded model.
Writes correspondences without labeling them correct or validating alignment.
"""
from __future__ import annotations

import json
import os
import time
import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import torch
from transformers import AutoModel


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cad', type=Path, required=True)
    parser.add_argument('--target', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    os.environ.setdefault('HF_HUB_DISABLE_XET', '1')
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    reference = Image.open(args.cad).convert('RGB')
    target = Image.open(args.target).convert('RGB')
    start = time.perf_counter()
    revision = 'ed25f3a31f01632728cabb09d1542f84ab7b0056'
    model = AutoModel.from_pretrained('facebook/dinov2-small', revision=revision, cache_dir=str(output / 'model-cache')).eval()
    size, patch = 336, 14
    mean = torch.tensor([.485, .456, .406]).view(1, 3, 1, 1)
    std = torch.tensor([.229, .224, .225]).view(1, 3, 1, 1)
    def extract(image):
        rgb = np.asarray(image.resize((size, size), Image.Resampling.LANCZOS), dtype=np.float32) / 255.
        tensor = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0)
        with torch.inference_mode():
            features = model(pixel_values=(tensor - mean) / std).last_hidden_state[0, 1:, :]
        return torch.nn.functional.normalize(features, dim=1), rgb
    a, reference_rgb = extract(reference)
    b, _ = extract(target)
    scores = a @ b.T
    ab = scores.argmax(dim=1); ba = scores.argmax(dim=0)
    count = size // patch
    matches = []
    for i in range(count * count):
        j = int(ab[i])
        if int(ba[j]) != i:
            continue
        x, y = i % count, i // count
        if reference_rgb[y*patch:(y+1)*patch, x*patch:(x+1)*patch].mean() < .025:
            continue
        matches.append({'cad_xy_normalized': [(x+.5)/count, (y+.5)/count],
                        'photo_xy_normalized': [((j % count)+.5)/count, ((j // count)+.5)/count],
                        'cosine_similarity': round(float(scores[i, j]), 4)})
    matches.sort(key=lambda item: item['cosine_similarity'], reverse=True)
    side = 600
    thumb_height = round(reference.height * side / reference.width)
    canvas = Image.new('RGB', (side*2, thumb_height), 'white')
    canvas.paste(reference.resize((side, thumb_height)), (0, 0))
    canvas.paste(target.resize((side, thumb_height)), (side, 0))
    draw = ImageDraw.Draw(canvas)
    for m in matches[:80]:
        x1,y1=m['cad_xy_normalized']; x2,y2=m['photo_xy_normalized']
        draw.line((int(x1*side),int(y1*thumb_height),int(side+x2*side),int(y2*thumb_height)), fill='lime', width=1)
    canvas.save(output/'correspondences.png')
    report = {'model':'facebook/dinov2-small', 'revision':revision, 'device':'cpu', 'input_size':size, 'mutual_matches':len(matches),
              'cad':str(args.cad), 'target':str(args.target),
              'seconds': round(time.perf_counter()-start, 3), 'validated':False,
              'warning':'Unverified patch similarity is not an alignment or detection confidence', 'matches':matches}
    (output/'correspondences.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print({key:value for key,value in report.items() if key != 'matches'})


if __name__ == '__main__':
    main()
