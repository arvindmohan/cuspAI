"""Persistent cache of cell means, shared across sample sizes and studies."""
import json
import sqlite3
import pandas as pd

BANDS=[f'A{i:02}' for i in range(64)]+['coverage']


def cached_cells(d, path, config, fetch):
    path.parent.mkdir(parents=True, exist_ok=True)
    namespace=json.dumps(config,sort_keys=True)
    keys=list(zip(d.x,d.y))
    db=sqlite3.connect(path)
    try:
        db.execute('CREATE TABLE IF NOT EXISTS cells (config TEXT,x INTEGER,y INTEGER,values_json TEXT,PRIMARY KEY(config,x,y))')
        found={(x,y): json.loads(row) for x,y,row in db.execute(
            'SELECT x,y,values_json FROM cells WHERE config=?',(namespace,))}
        missing=d.loc[[key not in found for key in keys]]
        for start in range(0,len(missing),100):
            batch=missing.iloc[start:start+100]
            response=fetch(batch).set_index('id',verify_integrity=True)
            if set(response.index)!=set(batch.id) or 'coverage' not in response:
                raise ValueError('Incomplete response. Batch not cached.')
            with db:
                for r in batch.itertuples():
                    values=response.loc[r.id].reindex(BANDS)
                    if pd.isna(values.coverage) or (values.coverage>0 and values.isna().any()):
                        continue
                    payload=values.to_json(double_precision=15)
                    db.execute('INSERT OR REPLACE INTO cells VALUES (?,?,?,?)',(namespace,int(r.x),int(r.y),payload))
                    found[r.x,r.y]=json.loads(payload)
        return pd.DataFrame([found.get(k,{}) for k in keys],columns=BANDS).assign(id=d.id.to_numpy())
    finally:
        db.close()
