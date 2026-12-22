"""Define paired linear-probe cohorts and buffered geographic folds locally."""

import hashlib
import math
from collections import Counter

PRIMARY = ("mean_tmax_c", "canopy_pct")
SECONDARY = ("tmax_range_c", "tmax_c", "snow_days")
TARGETS = PRIMARY + SECONDARY
DESIGN = dict(
    primary=list(PRIMARY),
    secondary=list(SECONDARY),
    folds=5,
    region_degrees=20,
    buffer_km=250,
    minimum_ae_coverage=0.9,
    minimum_train=50,
    minimum_test=5,
    minimum_test_regions=2,
)


def region(s):
    width = DESIGN["region_degrees"]
    return (
        math.floor((s["lat"] + 90) / width),
        math.floor(((s["lon"] + 180) % 360) / width),
    )


def assign_folds(sites, seed):
    """Greedily balance sites, grouping regions before seeing any labels."""
    counts = Counter(map(region, sites))

    def order(k):
        tie = hashlib.sha256(f"{seed}:{k}".encode()).digest()
        return -counts[k], tie

    loads = [0] * DESIGN["folds"]
    assignment = {}
    for k in sorted(counts, key=order):
        fold = min(range(len(loads)), key=loads.__getitem__)
        assignment[k] = fold
        loads[fold] += counts[k]
    return {s["id"]: assignment[region(s)] for s in sites}


def distance_km(a, b):
    lat1, lat2 = map(math.radians, (a["lat"], b["lat"]))
    delta = math.radians(a["lon"] - b["lon"])
    chord = (
        math.sin((lat1 - lat2) / 2) ** 2
        + math.cos(lat1) * math.cos(lat2) * math.sin(delta / 2) ** 2
    )
    return 12742 * math.asin(math.sqrt(min(1, chord)))


def spatial_splits(sites, seed):
    """Exclude nearby sites even across the antimeridian. Stable across years."""
    folds = assign_folds(sites, seed)
    output = []
    for fold in range(DESIGN["folds"]):
        test = [s for s in sites if folds[s["id"]] == fold]
        train = []
        excluded = []
        for s in sites:
            if folds[s["id"]] == fold:
                continue
            close = any(distance_km(s, t) < DESIGN["buffer_km"] for t in test)
            (excluded if close else train).append(s["id"])
        output.append(
            dict(
                fold=fold, train=train, test=[t["id"] for t in test], buffered=excluded
            )
        )
    return output


def exclusions(r, target):
    """One explicit exclusion reason per station-year and probe."""
    if r["mean"] is None or r["coverage"] < DESIGN["minimum_ae_coverage"]:
        return "low_or_missing_ae"
    if r[target] is None:
        return "missing_target"
    if not math.isfinite(r[target]):
        raise ValueError(f"Nonfinite {target}")
    return "eligible"


def cohort(sites, rows, splits, target):
    """All modalities must use these same IDs. Never impute an absent label."""
    by_id = {s["id"]: s for s in sites}
    labels = {r["id"]: r[target] for r in rows if exclusions(r, target) == "eligible"}
    for fold in splits:
        train = [sid for sid in fold["train"] if sid in labels]
        test = [sid for sid in fold["test"] if sid in labels]
        n_regions = len({region(by_id[sid]) for sid in test})
        ready = (
            len(train) >= DESIGN["minimum_train"]
            and len(test) >= DESIGN["minimum_test"]
            and n_regions >= DESIGN["minimum_test_regions"]
            and len({labels[i] for i in train}) >= 2
        )
        yield dict(
            fold=fold["fold"],
            train=train,
            test=test,
            test_regions=n_regions,
            ready=ready,
        )


def support(sites, rows, splits):
    probes = {}
    for key in TARGETS:
        folds = list(cohort(sites, rows, splits, key))
        probes[key] = dict(
            coverage=dict(Counter(exclusions(r, key) for r in rows)),
            train=[len(f["train"]) for f in folds],
            test=[len(f["test"]) for f in folds],
            test_regions=[f["test_regions"] for f in folds],
            ready=all(f["ready"] for f in folds),
        )
    return probes
