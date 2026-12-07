"""Batch inspection of every discovered real image."""
import argparse
import json
from pathlib import Path
import cv2
from src.dataset import discover, load
from src.inspection import inspect
from src.custom_input import load_custom


def save_result(result, stem, source, warning=''):
    result.table.to_csv(str(stem)+'_report.csv', index=False)
    if not cv2.imwrite(str(stem)+'_cad.png', result.cad_overlay):
        raise OSError(f'Could not write {stem}_cad.png')
    if not cv2.imwrite(str(stem)+'_real.png', result.real_overlay):
        raise OSError(f'Could not write {stem}_real.png')
    Path(str(stem)+'_alignment.json').write_text(json.dumps({'source': str(source), 'warning': warning, **result.alignment}, indent=2), encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('data'))
    parser.add_argument('--output', type=Path, default=Path('outputs'))
    parser.add_argument('--image', type=Path, help='Inspect just this discovered photograph')
    parser.add_argument('--landmarks', type=Path, help='JSON file of manual CAD/real point pairs; requires --image')
    parser.add_argument('--cad', type=Path, help='Custom CAD reference image')
    parser.add_argument('--mask', type=Path, help='Custom lossless stencil mask')
    parser.add_argument('--mapping', type=Path, help='Custom component mapping JSON')
    args = parser.parse_args()
    if args.landmarks and not args.image:
        parser.error('--landmarks requires --image')
    landmarks = json.loads(args.landmarks.read_text(encoding='utf-8')) if args.landmarks else None
    if any((args.cad, args.mask, args.mapping)):
        if not all((args.cad, args.mask, args.mapping, args.image)):
            parser.error('Custom mode requires --cad, --mask, --mapping, and --image')
        cad, mask, entries, photo = load_custom(args.cad, args.mask, args.mapping, args.image)
        result = inspect(cad, mask, entries, photo, landmarks=landmarks)
        args.output.mkdir(parents=True, exist_ok=True)
        save_result(result, args.output / 'custom', args.image)
        print(args.image, result.alignment, result.table.status.value_counts().to_dict(), flush=True)
        return
    datasets = discover(args.data)
    if not datasets:
        parser.error('No datasets found')
    failures = []
    processed = 0
    for ds in datasets:
        cad, mask, entries = load(ds)
        folder = args.output / (ds.directory.relative_to(args.data).as_posix() or 'root')
        folder.mkdir(parents=True, exist_ok=True)
        for image in ds.images:
            if args.image and image.resolve() != args.image.resolve():
                continue
            try:
                result = inspect(cad, mask, entries, cv2.imread(str(image), cv2.IMREAD_COLOR), landmarks=landmarks)
                processed += 1
                stem = folder / image.stem
                save_result(result, stem, image, ds.warning)
                print(image, result.alignment, result.table.status.value_counts().to_dict(), flush=True)
            except Exception as exc:
                failures.append(f'{image}: {exc}')
                print('ERROR', failures[-1], flush=True)
    if args.image and not processed and not failures:
        parser.error('Selected image is not a discovered photograph')
    if failures:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
