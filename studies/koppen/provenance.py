"""Content-bound output folders. Publish completed shards via atomic rename."""
from contextlib import contextmanager
from pathlib import Path
import hashlib
import importlib.metadata
import json
import os
import platform


def digest(path):
    with Path(path).open('rb') as stream:
        h = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
        return h.hexdigest()


def workspace(dest, inputs, options=None):
    code = Path(__file__).resolve().parent
    manifest = dict(inputs={str(p.resolve()): digest(p) for p in inputs},
                    source={p.name:digest(p) for p in code.glob('*.py')},
                    python=platform.python_version(), options=options,
                    environment={p.metadata['Name']:p.version for p in importlib.metadata.distributions()
                                 if p.metadata['Name']})
    text = json.dumps(manifest,sort_keys=True,indent=2)
    dest.mkdir(parents=True,exist_ok=True)
    path = dest/'manifest.json'
    if path.exists():
        if path.read_text()!=text:
            raise ValueError('Inputs, code, settings or environment changed. Use a new directory.')
    elif any(dest.iterdir()):
        raise ValueError('Cannot resume an unverified run')
    else:
        path.write_text(text)
    return dest


@contextmanager
def atomic(path):
    tmp=path.with_name(path.name+'.partial')
    yield tmp
    os.replace(tmp,path)


def grid_keys(d):
    import numpy as np
    from pyproj import Transformer
    xy=d[['x','y']].to_numpy(float)
    if not np.isfinite(xy).all() or not (xy==np.floor(xy)).all():
        raise ValueError('Grid coordinates must be integers')
    lon,lat=Transformer.from_crs(6933,4326,always_xy=True).transform(
        (xy[:,0]+.5)*10000,(xy[:,1]+.5)*10000)
    if not np.allclose(d[['lon','lat']],np.column_stack([lon,lat]),atol=1e-5,rtol=0):
        raise ValueError('Cell centers do not match grid indices')
    return [f'6933_10km_{int(x)}_{int(y)}' for x,y in xy]
