"""Portable content manifests. Only explicitly packaged directories travel."""
from datetime import datetime,timezone
from pathlib import Path
import json
import platform
import importlib.metadata as metadata
import os
from provenance import atomic,digest

CONFIG=dict(collection='GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL',year=2022,
            mask='ESA/WorldCover/v200 land except water',grid='EPSG:6933',
            cell_m=10000,scale=10,version=1)


def now():
    return datetime.now(timezone.utc).isoformat()


def save(path,data):
    with atomic(path) as temp:
        temp.write_text(json.dumps(data,indent=2,sort_keys=True,allow_nan=False)+'\n')


def log(root,event,**fields):
    with (root/'events.jsonl').open('a') as out:
        out.write(json.dumps(dict(time=now(),event=event,**fields))+'\n')


def inventory(root):
    for path in sorted(root.rglob('*')):
        if path.is_symlink():
            raise ValueError(f'No symlinks in portable packages: {path}')
        if path.is_file() and path!=root/'manifest.json':
            yield path.relative_to(root).as_posix(),path


def seal(root,kind,**fields):
    if (root/'manifest.json').exists():
        raise FileExistsError(root)
    files={name:dict(bytes=p.stat().st_size,sha256=digest(p)) for name,p in inventory(root)}
    info=dict(kind=kind,schema=1,created=now(),files=files,python=platform.python_version(),
              packages={p.metadata['Name']:p.version for p in metadata.distributions() if p.metadata['Name']},
              code={p.name:digest(p) for p in Path(__file__).parent.glob('*.py')},**fields)
    save(root/'manifest.json',info)
    print(kind, digest(root/'manifest.json'), sum(v['bytes'] for v in files.values()),'payload bytes')


def verify(root,kind,expected=None):
    path=root/'manifest.json'
    if expected and digest(path)!=expected:
        raise ValueError('Manifest differs from pinned digest')
    info=json.loads(path.read_text())
    if info['schema']!=1 or info['kind']!=kind:
        raise ValueError(f'Expected {kind} v1')
    actual=dict(inventory(root))
    if actual.keys()!=info['files'].keys():
        raise ValueError('Package file list changed')
    for name,p in actual.items():
        record=info['files'][name]
        if p.stat().st_size!=record['bytes'] or digest(p)!=record['sha256']:
            raise ValueError(f'Corrupt file: {name}')
    if kind in ('request','response') and info['config']!=CONFIG:
        raise ValueError('Unsupported extraction settings')
    return info


def publish(temp,final):
    if final.exists():
        raise FileExistsError(final)
    os.rename(temp,final)
