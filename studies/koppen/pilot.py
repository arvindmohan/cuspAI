"""Convert the original six-continent 300-cell pilot into a portable release."""
from pathlib import Path
import argparse
import shutil
import numpy as np
import pandas as pd
from collect import freeze
from packages import save, seal
from provenance import digest, grid_keys

RECORD = """# Study I pilot · 300 cells

This offline replay uses the previous 300 terrestrial cells across Africa, Asia,
Europe, North America, South America and Oceania. Seed 42, Natural Earth low
resolution country polygons, 10 km EPSG:6933 cell centers. Antarctica was
excluded. Small islands, coasts and polar regions are poorly represented.

- 2022 Google AlphaEarth V1 annual A00–A63 means over valid 10 m samples,
  excluding ESA WorldCover 2021 v200 permanent water. Coverage conditional on land.
- WorldClim 2.1 five arc-minute 1970–2000 monthly temperature (°C), monthly
  precipitation totals (mm) and elevation (m), averaged by footprint.
- ERA5-Land MONTHLY_AGGR via Earth Engine, 1971–2000 and 1991–2020 calendar
  month averages of 2 m temperature (°C) and precipitation totals (mm).
  These cached references predate the CDS collector used for the full job.
- Beck 1991–2020 Köppen–Geiger 0.00833333° mode within each footprint.

Original data and acquisition scripts remain unchanged. Grid keys replace
sequential IDs. This replay checks the offline analysis, not live collection.
"""


def convert(source, work, release):
    files=['input.csv','coverage.csv','beck_codes.csv']
    raw=pd.read_csv(source/'input.csv')
    if len(raw)!=300 or raw.continent.nunique()!=6 or not raw.equals(pd.read_csv(source/'coverage.csv')):
        raise ValueError('Expected the original complete six-continent 300-cell pilot')
    draft=work/'draft'
    draft.mkdir(parents=True)
    audit=draft/'audit'
    audit.mkdir()
    save(audit/'original.json',{name:digest(source/name) for name in files})
    raw['original_id']=raw.id
    raw['id']=grid_keys(raw)
    raw['representative']=True
    raw['observation']=False
    raw['included']=True
    raw['fold']=np.minimum(4,((raw.lon+180)//72).astype(int))
    for name in ('input','coverage','transfer'):
        raw.to_csv(draft/f'{name}.csv',index=False)
    shutil.copyfile(source/'beck_codes.csv',draft/'beck_codes.csv')
    (draft/'README.md').write_text(RECORD)
    seal(draft,'draft',version='pilot-300-v1')
    freeze(work,release)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ['source','work','release']:
        parser.add_argument(name,type=Path)
    convert(**vars(parser.parse_args()))
