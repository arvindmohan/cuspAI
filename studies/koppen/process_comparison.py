"""H14. Compare relative transfer gains only at shared sites and seeds."""
from itertools import combinations
import numpy as np
import pandas as pd


def process_comparison(data):
    keys = ['id','block','seed','budget']
    rows = []
    subset = data[data.strategy.isin(['S1','S3','S4','S5','S6','S7'])]
    wide = subset.pivot(index=keys+['task'], columns='strategy', values='mae')
    for challenger, baseline in [('S6','S3'),('S7','S6'),('S7','S5'),('S5','S4'),('S7','S1')]:
        if not {challenger, baseline}.issubset(wide.columns):
            continue
        complete = wide[[challenger,baseline]].dropna().reset_index()
        for budget, group in complete.groupby('budget'):
            by_task = {name:part.set_index(keys)[[challenger,baseline]]
                       for name,part in group.groupby('task')}
            for first, second in combinations(by_task,2):
                a,b = by_task[first],by_task[second]
                common = a.index.intersection(b.index)
                if common.empty:
                    continue
                # Use the same site weights within both outcomes, regardless of
                # observation frequency. Relative gains cancel disparate units.
                def gain(frame):
                    means = frame.loc[common].groupby(level='id').mean().mean()
                    if means[baseline] == 0:
                        return np.nan
                    return 1-means[challenger]/means[baseline]
                g1,g2 = gain(a),gain(b)
                rows.append([challenger,baseline,budget,first,second,
                             common.get_level_values('id').nunique(),g1,g2,g1-g2])
    return pd.DataFrame(rows,columns=['strategy','baseline','budget','first','second',
                                     'shared_sites','first_gain','second_gain','gain_difference'])
