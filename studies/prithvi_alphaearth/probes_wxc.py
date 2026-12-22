import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from design_wxc import cohort, spatial_splits, region


def lookup(sites, lat, lon):
    if (
        len(lat) != 361
        or len(lon) != 576
        or not np.allclose(abs(np.diff(lat)), 0.5)
        or not np.allclose(np.diff(lon), 0.625)
    ):
        raise ValueError("unexpected grid")
    return np.array(
        [
            [
                np.argmin(abs(lat[:-1] - s["lat"])) // 2,
                np.argmin(abs((lon - s["lon"] + 180) % 360 - 180)) // 2,
            ]
            for s in sites
        ]
    )


def indices(rc, order):
    r, c = rc.T
    if not np.array_equal(np.sort(order), np.arange(216)):
        raise ValueError("mask")
    return np.argsort(order)[r // 15 * 18 + c // 16], r % 15 * 16 + c % 16


def views(sites, rows, p, w):
    by = {r["id"]: r for r in rows}
    if len(rows) != len(sites) or len(by) != len(rows):
        raise ValueError("panel")
    a = np.array(
        [
            by[s["id"]]["mean"] if by[s["id"]]["mean"] is not None else [np.nan] * 64
            for s in sites
        ]
    )
    if a.shape != (len(rows), 64):
        raise ValueError("bands")
    lon = np.radians([s["lon"] for s in sites])
    g = np.column_stack(([s["lat"] for s in sites], np.sin(lon), np.cos(lon)))
    if not np.isfinite(p).all() or not np.isfinite(w).all():
        raise ValueError("features")
    return {"G": g, "W": w, "A": a, "P": p, "A+W": np.c_[a, w], "A+P": np.c_[a, p]}


def fit(x, y, tr, te, reduce, alphas):
    scale = StandardScaler().fit(x[tr])
    a, b = scale.transform(x[tr]), scale.transform(x[te])
    if reduce:
        pc = PCA(32, svd_solver="full").fit(a)
        if pc.singular_values_[-1] < 1e-10:
            raise ValueError("PCA rank")
        a, b = pc.transform(a), pc.transform(b)
    return np.array(
        [Ridge(alpha=k, solver="cholesky").fit(a, y[tr]).predict(b) for k in alphas]
    )


def evaluate(sites, rows, splits, rc, features, target):
    idx = {s["id"]: i for i, s in enumerate(sites)}
    labels = {r["id"]: r[target] for r in rows}
    y = np.array([labels[k] for k in idx], float)

    def partition(f):
        a, b = ([idx[k] for k in f[key]] for key in ("train", "test"))
        if not a or not b or set(map(tuple, rc[a])) & set(map(tuple, rc[b])):
            raise ValueError("empty or leaking split")
        return a, b

    folds = list(cohort(sites, rows, splits, target))
    if not all(f["ready"] for f in folds):
        return []
    records = []
    partitions = [(f, *partition(f)) for f in folds]
    nested = [
        (f, tr, te, [partition(i) for i in spatial_splits([sites[j] for j in tr], 42)])
        for f, tr, te in partitions
    ]
    can_reduce = all(len(a) > 32 for _, _, _, inner in nested for a, b in inner)
    grid = [0.01, 0.1, 1, 10, 100, 1000]
    for f, tr, te, inner in nested:
        for name, x in {"mean": None, **features}.items():
            for reduced in (
                [False, True] if name in ("A", "P", "A+P", "A+W") else [False]
            ):
                alpha = None
                pred = np.full(len(te), y[tr].mean())
                if x is not None:
                    if reduced and not can_reduce:
                        continue
                    losses = [
                        abs(fit(x, y, a, b, reduced, grid) - y[b]) for a, b in inner
                    ]
                    alpha = grid[np.concatenate(losses, axis=1).mean(1).argmin()]
                    pred = fit(x, y, tr, te, reduced, [alpha])[0]
                for j, v in zip(te, pred):
                    records.append(
                        dict(
                            id=sites[j]["id"],
                            region=region(sites[j]),
                            fold=f["fold"],
                            target=target,
                            view=name,
                            pca=reduced,
                            alpha=alpha,
                            observed=y[j],
                            prediction=v,
                            residual=v - y[j],
                            absolute_error=abs(v - y[j]),
                        )
                    )
    return records


def paired_gains(frame):
    """Resample outer test regions with fixed predictions and paired errors."""
    for reduced, subset in frame.groupby("pca"):
        errors = subset.pivot(
            index=["region", "id"], columns="view", values="absolute_error"
        )
        if "A+P" not in errors:
            continue
        if errors.isna().any().any() or len(errors) != frame.id.nunique():
            raise ValueError("unmatched predictions")
        for reference in ["A", "P", "A+W"]:
            delta = errors[reference] - errors["A+P"]
            regions = delta.groupby(level=0).agg(["sum", "size"])
            choices = np.random.default_rng(42).integers(
                len(regions), size=(2000, len(regions))
            )
            samples = regions["sum"].to_numpy()[choices].sum(1) / regions[
                "size"
            ].to_numpy()[choices].sum(1)
            lo, hi = np.percentile(samples, [2.5, 97.5])
            yield dict(
                target=frame.target.iloc[0],
                reference=reference,
                pca=reduced,
                gain=delta.mean(),
                low=lo,
                high=hi,
                regions=len(regions),
            )
