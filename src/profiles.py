"""Local, immutable assembly calibration profiles with file integrity checks."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import uuid
import cv2

from src.custom_input import load_custom_bytes, load_photo_bytes

FILES = ('cad', 'mask', 'mapping', 'reference')


def digest(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def save_profile(root: Path, name: str, files: dict[str, bytes], calibration: dict, regions: dict) -> str:
    """Create a new profile; saving never overwrites an existing profile."""
    if not isinstance(name, str) or not 1 <= len(name.strip()) <= 120:
        raise ValueError('Assembly name must contain 1–120 characters')
    if not set(FILES) <= set(files) or any(not isinstance(files[k], bytes) for k in files):
        raise ValueError('CAD, mask, mapping and reference files are required')
    cad, labels, entries, reference = load_custom_bytes(files['cad'], files['mask'], files['mapping'], files['reference'])
    if not isinstance(calibration, dict) or not isinstance(regions, dict):
        raise ValueError('Calibration and regions must be objects')
    allowed = {str(x['StencilValue']) for x in entries}
    extra = set(files) - set(FILES)
    if any(not k.startswith('empty:') or k[6:] not in allowed for k in extra):
        raise ValueError('Invalid empty-example component ID')
    for key in extra: load_photo_bytes(files[key])
    if not set(regions) <= allowed:
        raise ValueError('Region overrides contain unknown stencil IDs')
    for key, item in regions.items():
        if not isinstance(item, dict) or type(item.get('dx', 0)) is not int or type(item.get('dy', 0)) is not int:
            raise ValueError(f'Invalid offset for component {key}')
        if abs(item.get('dx', 0)) > reference.shape[1] or abs(item.get('dy', 0)) > reference.shape[0]:
            raise ValueError(f'Offset for component {key} exceeds the reference image')
        if type(item.get('reviewed', False)) is not bool or type(item.get('present', False)) is not bool:
            raise ValueError(f'Invalid review state for component {key}')
        if type(item.get('empty_reviewed', False)) is not bool:
            raise ValueError(f'Invalid empty-example review state for component {key}')
        if item.get('empty_reviewed') and 'empty:'+key not in files:
            raise ValueError(f'Reviewed empty example is missing for component {key}')
        if 'decision' in item:
            if item['decision'] not in ('approved','rejected','skipped','needs_review'):
                raise ValueError(f'Invalid mapping decision for component {key}')
            if item['decision']=='approved':
                from src.assisted_mapping import validate_box
                validate_box(item.get('reference_box'),reference.shape)
                if item.get('reviewed') is not True or item.get('present') is not True:
                    raise ValueError(f'Approved component {key} must be explicitly reviewed and present in reference')
                if not (labels==int(key)).any():
                    raise ValueError(f'Component {key} has no CAD stencil pixels')
            elif item.get('reviewed') or item.get('present'):
                raise ValueError(f'Skipped or rejected component {key} cannot be marked reviewed or present')
    from src.reference_inspection import calibration as evaluate_calibration
    try:
        matrix,quality=evaluate_calibration(cad.shape,reference.shape,calibration)
        transform=matrix.tolist()
    except (ValueError, TypeError, cv2.error) as exc:
        quality={'valid':False,'reason':str(exc)}; transform=None
    profile_id = uuid.uuid4().hex
    payload = {'version': 1, 'id': profile_id, 'name': name.strip(),
               'files': {k: digest(files[k]) for k in FILES},
               'empty_examples': {key[6:]:digest(files[key]) for key in extra},
               'cad_shape': list(cad.shape[:2]), 'reference_shape': list(reference.shape[:2]),
               'components': [{'id':e['StencilValue'],'name':e['Name']} for e in entries],
               'calibration': calibration, 'calibration_quality':quality, 'cad_to_reference':transform,
               'regions': regions}
    manifest = json.dumps(payload, indent=2, allow_nan=False)
    root.mkdir(parents=True, exist_ok=True)
    folder = root / profile_id
    folder.mkdir()
    for key in FILES:
        (folder / (key + '.bin')).write_bytes(files[key])
    for key in extra:
        (folder / ('empty_' + key[6:] + '.bin')).write_bytes(files[key])
    (folder / 'profile.json').write_text(manifest, encoding='utf-8')
    return profile_id


def load_profile(root: Path, profile_id: str) -> tuple[dict, dict[str, bytes]]:
    if not re.fullmatch(r'[0-9a-f]{32}', profile_id):
        raise ValueError('Invalid profile ID')
    folder = root / profile_id
    profile = json.loads((folder / 'profile.json').read_text(encoding='utf-8'))
    if profile.get('id') != profile_id or profile.get('version') != 1:
        raise ValueError('Invalid profile manifest')
    files = {key:(folder / (key + '.bin')).read_bytes() for key in FILES}
    if any(digest(files[key]) != profile['files'].get(key) for key in FILES):
        raise ValueError('Profile input integrity check failed')
    for key,expected in profile.get('empty_examples',{}).items():
        if not re.fullmatch(r'[1-9][0-9]{0,2}',key) or int(key)>255:
            raise ValueError('Invalid stored empty-example ID')
        content=(folder / ('empty_'+key+'.bin')).read_bytes()
        if digest(content)!=expected: raise ValueError('Profile empty-example integrity check failed')
        files['empty:'+key]=content
    return profile, files


def list_profiles(root: Path) -> list[dict]:
    if not root.exists(): return []
    profiles = []
    for path in sorted(root.iterdir()):
        if path.is_dir() and re.fullmatch(r'[0-9a-f]{32}', path.name):
            try:
                profile = json.loads((path / 'profile.json').read_text(encoding='utf-8'))
                if profile.get('id') == path.name and profile.get('version') == 1:
                    profiles.append({'id':path.name, 'name':str(profile.get('name','Unnamed'))})
            except (OSError, ValueError, TypeError):
                continue
    return profiles
