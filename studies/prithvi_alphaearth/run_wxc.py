"""Run a verified spatial release on Perlmutter."""

import os, sys, time, resource, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from offline_wxc import open_bundle, write, read, digest
from design_wxc import TARGETS
from probes_wxc import lookup, views, evaluate, paired_gains
from encode_wxc import setup, inputs, encode, WEATHER


def pool(shards):
    p = np.stack([s["p"] for s in shards])
    w = np.concatenate([s["w"] for s in shards])
    if (
        len(p) != 24
        or len(w) != 48
        or not np.isfinite(p).all()
        or not np.isfinite(w).all()
    ):
        raise ValueError("coverage")
    return p.mean(0), np.concatenate([w.mean(0), w.std(0)], axis=1)


def score(bundle, out, rc, shards):
    p, w = pool(shards)
    sites, rows = bundle["sites"], bundle["panels"][2020]
    features = views(sites, rows, p[-1], w)
    np.savez(out / "annual.npz", layers=p, **features)
    summary = []
    gains = []
    fold_scores = []
    for target in TARGETS:
        records = evaluate(sites, rows, bundle["splits"], rc, features, target)
        if not records:
            print("Insufficient support", target)
            continue
        frame = pd.DataFrame(records)
        gains.extend(paired_gains(frame))
        fold_scores.append(
            frame.groupby(["target", "view", "pca", "fold"])
            .absolute_error.agg(["mean", "size"])
            .reset_index()
        )
        frame.to_csv(out / f"{target}.csv", index=False)
        for (view, reduced), group in frame.groupby(["view", "pca"]):
            if group.id.duplicated().any():
                raise ValueError("duplicate prediction")
            variance = group.observed.var(ddof=0)
            summary.append(
                dict(
                    target=target,
                    view=view,
                    pca=reduced,
                    n=len(group),
                    mae=group.absolute_error.mean(),
                    r2=1 - (group.residual**2).mean() / variance if variance else None,
                )
            )
    pd.DataFrame(gains).to_csv(out / "gains.csv", index=False)
    if fold_scores:
        pd.concat(fold_scores).to_csv(out / "folds.csv", index=False)
    pd.DataFrame(summary).to_csv(out / "metrics.csv", index=False)


def main(mode):
    if mode not in ("profile", "full"):
        raise ValueError(mode)
    pin = os.environ["PIN"]
    b = open_bundle(Path(os.environ["DATA"]), pin)
    out = Path(os.environ["OUT"]).resolve()
    schedule = b["plan"]["schedule"]
    if (
        out.is_relative_to(b["root"].resolve())
        or b["plan"]["config"]["purpose"] != "spatial"
        or len(schedule) != 24
    ):
        raise ValueError("release or output")
    out.mkdir(parents=True, exist_ok=True)
    meta = dict(
        pin=pin,
        schedule=schedule,
        sites=[s["id"] for s in b["sites"]],
        weather=WEATHER,
        weather_units=["K", "kg kg-1", "Pa", "m s-1", "m s-1"],
        precision="float32",
        cuda=torch.version.cuda,
        python=sys.version,
        numpy=np.__version__,
        pandas=pd.__version__,
        layers=[
            "encoder.lgl_block.transformers.0",
            "encoder.lgl_block.transformers.12",
            "encoder",
        ],
        torch=str(torch.__version__),
        device=torch.cuda.get_device_name(),
        code={p.name: digest(p) for p in Path(__file__).parent.glob("*.py")},
    )
    if (out / "run.json").exists():
        if read(out / "run.json") != meta:
            raise ValueError("incompatible resume")
    elif any(out.iterdir()):
        raise ValueError("use empty output")
    else:
        write(out / "run.json", meta)
    with zipfile.ZipFile(b["root"] / "model-source.zip") as z:
        z.extractall(out / "source")
    sys.path.insert(0, str(next((out / "source").glob("*/PrithviWxC")).parent))
    ds, cls, args = setup(b["model"])
    rc = lookup(b["sites"], ds.lats, ds.lons)
    np.savez(out / "mapping.npz", rc=rc, lat=ds.lats[:-1], lon=ds.lons)
    model = cls(**args)
    weights = torch.load(
        b["model"] / "prithvi.wxc.2300m.v1.pt",
        map_location="cpu",
        weights_only=True,
        mmap=True,
    )
    model.load_state_dict(weights.get("model_state", weights), strict=True)
    del weights
    model.requires_grad_(False).eval().cuda()
    shards = []
    for i, pair in enumerate(schedule):
        path = out / f"pair-{i:02}.npz"
        if not path.exists() or i == 0:
            start = time.monotonic()
            batch, w = inputs(ds, pair, rc)
            p = encode(model, batch, rc)
            if i == 0:
                repeat = encode(model, batch, rc)
                np.testing.assert_allclose(p, repeat, rtol=1e-4, atol=1e-5)
                print("max difference", abs(p - repeat).max())
            tmp = path.with_suffix(".tmp.npz")
            np.savez(tmp, p=p, w=w, pin=pin, index=i)
            tmp.replace(path)
            print(
                pair,
                time.monotonic() - start,
                "seconds",
                torch.cuda.max_memory_allocated(),
                "GPU bytes",
                resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                "RSS KiB",
                path.stat().st_size,
                "output bytes",
                flush=True,
            )
        with np.load(path) as shard:
            if shard["pin"] != pin or shard["index"] != i:
                raise ValueError(path)
            shards.append(dict(shard))
        if mode == "profile":
            return
    score(b, out, rc, shards)


if __name__ == "__main__":
    main(sys.argv[1])
