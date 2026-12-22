"""Build Study II panels from dated observations, without looking up future predictors."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

# Direct measurements at validity time. Anomaly baselines must be supplied
# independently, frozen before evaluation and day-of-year matched.
DIRECT = {'et':'et_mm_day', 'streamflow':'runoff_mm_day',
          'soil_temperature':'soil_temp_c', 'active_layer_thickness':'active_layer_cm'}
ANOMALY = {'soil_moisture_anomaly':'theta', 'gpp_anomaly':'gpp'}
EVENT = {'snow_disappearance':'snow_free', 'drought_recovery':'recovered'}


def build(d, task, days):
    d = d.copy()
    d['issued'] = pd.to_datetime(d['issued'], utc=True, errors='raise')
    d['known'] = pd.to_datetime(d['known'], utc=True, errors='raise')
    if d.duplicated(['id','issued']).any() or (d.known>d.issued).any():
        raise ValueError('Duplicate dates or future features')
    if days < 1:
        raise ValueError('Positive horizon required')
    d = d.sort_values(['id','issued']).reset_index(drop=True)
    features = [k for k in d if k.startswith('x_')]
    if not features:
        raise ValueError('Provide time-available drivers as x_ columns')
    panel = d[['id','issued','known',*[v for v in ('lon','lat') if v in d],*features]].copy()
    if task in EVENT:
        # Explicit, predeclared event starts. An unresolved event is censored,
        # never coded as instantaneous recovery.
        event = EVENT[task]
        start = d['start'].eq(1)
        end = pd.to_datetime(d[event],utc=True,errors='raise')
        duration = (end-d.issued)/pd.Timedelta(days=1)
        panel['valid'] = end
        panel['target'] = duration.where(start & (duration>0) & (duration<=days))
    else:
        panel['valid'] = d.issued + pd.Timedelta(days=days)
        index = pd.MultiIndex.from_frame(d[['id','issued']])

        def future(column, lag):
            dates = pd.MultiIndex.from_arrays([d.id,d.issued+pd.Timedelta(days=lag)])
            return pd.Series(pd.Series(d[column].to_numpy(),index=index).reindex(dates).to_numpy(),index=d.index)

        if task in DIRECT:
            panel['target'] = future(DIRECT[task],days)
        elif task in ANOMALY:
            field = ANOMALY[task]
            panel['target'] = future(field,days)-future(field+'_normal',days)
        elif task=='drydown':
            # Positive means drying. Condition labels on complete dry spells.
            keep = d.rain_mm.ge(1)
            for t in range(1,days+1):
                rain = future('rain_mm',t)
                keep &= rain.ge(0) & rain.lt(1)
            panel['target'] = ((d.theta-future('theta',days))/days).where(keep)
        else:
            raise ValueError(task)
    return panel.dropna().reset_index(drop=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('observations',type=Path)
    cli.add_argument('task',choices=[*DIRECT,*ANOMALY,*EVENT,'drydown'])
    cli.add_argument('days',type=int)
    cli.add_argument('panels',type=Path)
    args=cli.parse_args()
    result=build(pd.read_csv(args.observations),args.task,args.days)
    if result.empty:
        raise ValueError('No eligible outcomes')
    args.panels.mkdir(exist_ok=True,parents=True)
    result.to_csv(args.panels/(args.task+'.csv'),index=False,mode='x')
