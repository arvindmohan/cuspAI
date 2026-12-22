"""H6. Fit affine precipitation probes without using any test embeddings."""
import numpy as np
import pandas as pd
from provenance import atomic
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge


def fit(x, y, mode, alpha=10.):
    import cvxpy as cp
    scaler = StandardScaler().fit(x)
    z = scaler.transform(x)
    if mode == 'ridge':
        model = Ridge(alpha=alpha).fit(z, y)
        weights = model.coef_ / scaler.scale_
        return weights, model.intercept_ - scaler.mean_ @ weights

    # Keep the cone and residuals near unit scale in wet and dry months.
    # Rescaling the entire objective preserves the ridge minimizer.
    scale = max(float(np.sqrt(np.mean(y**2))), 1.)
    y = y / scale
    w = cp.Variable(x.shape[1])
    b = cp.Variable()
    original = cp.multiply(1 / scaler.scale_, w)
    offset = b - scaler.mean_ @ original
    if mode == 'train':
        constraints = [z @ w + b >= 0]
    elif mode == 'ball':
        constraints = [offset >= cp.norm(original, 2)]
    else:
        raise ValueError(mode)
    # QR compresses the squared residual objective, preserving its norm.
    r = np.linalg.qr(np.column_stack((z, np.ones(len(x)), y)), mode='r') / np.sqrt(len(x))
    loss = cp.sum_squares(r @ cp.hstack([w, b, -1.])) + (alpha / len(x)) * cp.sum_squares(w)
    problem = cp.Problem(cp.Minimize(loss), constraints)
    try:
        problem.solve(solver="CLARABEL")
    except cp.error.SolverError as error:
        raise RuntimeError(str(error)) from error
    if problem.status != cp.OPTIMAL:
        raise RuntimeError(f'{mode} solver status {problem.status}')
    weights, intercept = original.value * scale, float(offset.value) * scale
    minimum = (intercept - np.linalg.norm(weights) if mode == 'ball'
               else np.min(x @ weights + intercept))
    if minimum < -1e-6:
        raise ValueError(f'{mode} constraint violated by {-minimum:g} mm')
    return weights, intercept


def compare(d, x, y, folds, group, dest):
    from climate import MONTHS
    if np.linalg.norm(x, axis=1).max() > 1 + 1e-6:
        raise ValueError('Check embedding scale before applying unit-ball constraint')
    records = []
    for mode in ('ridge', 'train', 'ball'):
        out = np.full_like(y[:, 12:], np.nan)
        for index, (_, train, test) in enumerate(folds):
            for j in range(12):
                file=dest/"checkpoints"/f"H6-{group}-{mode}-{index}-{j}.npy"
                if file.exists():
                    out[test,j]=np.load(file,allow_pickle=False)
                    continue
                w, b = fit(x[train], y[train, 12+j], mode)
                out[test, j] = x[test] @ w + b
                with atomic(file) as tmp, tmp.open("wb") as stream:
                    np.save(stream,out[test,j])
        if not np.isfinite(out).all() or (mode == 'ball' and out.min() < -1e-5):
            raise ValueError(f'Invalid {mode} predictions')
        pd.DataFrame(out, index=d.id, columns=MONTHS[12:]).to_csv(
            dest/f'precip-{group}-{mode}.csv')
        for j, month in enumerate(MONTHS[12:]):
            raw = out[:, j]
            t = y[:, 12+j]
            for treatment, p in [('raw', raw), ('clipped', raw.clip(0))]:
                e = p - t
                records.append(dict(split=group, model=mode, month=month,
                                    treatment=treatment, raw_negative=(raw < -1e-6).mean(),
                                    minimum_mm=raw.min(), bias_mm=e.mean(),
                                    mae_mm=np.abs(e).mean(), rmse_mm=np.sqrt(e @ e / len(e))))
    pd.DataFrame(records).to_csv(dest/f'constraint-{group}.csv', index=False)
