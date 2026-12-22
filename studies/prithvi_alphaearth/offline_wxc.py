"""Local-only experiment contract, release validation and input access. Python 3.10+."""

import argparse
import calendar
import datetime as dt
import hashlib
import json
import math
from pathlib import Path
from design_wxc import DESIGN, TARGETS, PRIMARY, spatial_splits, support

MODEL = "ibm-nasa-geospatial/Prithvi-WxC-1.0-2300M"
REV = "e2f62b3e19890f1a5e225bb123acb4b33df85ef8"
CODE = "79dabfcd17abe77e2d5c696707c0164a04f2ec01"
AE = "GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL"
TREES = "MODIS/061/MOD44B"
NOAA = "https://www.ncei.noaa.gov/pub/data/ghcn/daily/"
BANDS = [f"A{i:02}" for i in range(64)]
WEIGHTS = "prithvi.wxc.2300m.v1.pt"


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_text())


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n")
    tmp.replace(path)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def plan(cfg):
    require(
        set(cfg)
        == set(
            "version years days hours_utc max_sites seed assumptions purpose".split()
        ),
        "Check config keys",
    )
    require(cfg["purpose"] in ("smoke", "spatial"), "Expected smoke or spatial")
    for key, options in [
        ("years", range(2017, 2100)),
        ("days", range(1, 32)),
        ("hours_utc", [6, 12, 18]),
    ]:
        vals = cfg[key]
        require(
            isinstance(vals, list)
            and vals
            and vals == sorted(set(vals))
            and all(type(v) == int and v in options for v in vals),
            key,
        )
    require(
        type(cfg["max_sites"]) == int
        and cfg["max_sites"] >= 2
        and type(cfg["seed"]) == int,
        "site budget or seed",
    )
    require(
        all(
            isinstance(cfg[k], str) and cfg[k].strip()
            for k in ("version", "assumptions")
        ),
        "version and assumptions required",
    )
    assets = {WEIGHTS, "config.yaml", "README.md"}
    for field in ["surface", "vertical"]:
        for stat in ["musigma", "anomaly_variance", "temporal_variance"]:
            assets.add(f"climatology/{stat}_{field}.nc")
    schedule = []
    for y in cfg["years"]:
        for m in range(1, 13):
            dates = [
                dt.date(y, m, d)
                for d in cfg["days"]
                if d <= calendar.monthrange(y, m)[1]
            ]
            require(dates, "No sample for a month")
            for date in dates:
                for stem in ["MERRA2_sfc", "MERRA_pres"]:
                    assets.add(f"merra-2/{stem}_{date:%Y%m%d}.nc")
                doy = min(date.timetuple().tm_yday, 365)
                for hour in cfg["hours_utc"]:
                    schedule.append([date.isoformat(), hour - 6, hour, doy])
                    for field in ["surface", "vertical"]:
                        assets.add(
                            f"climatology/climate_{field}_doy{doy:03}_hour{hour:02}.nc"
                        )
    return dict(
        config=cfg,
        probe_design=DESIGN,
        model=MODEL,
        revision=REV,
        implementation=CODE,
        assets=sorted(assets),
        schedule=schedule,
        schedule_columns=["date", "previous_utc", "current_utc", "climate_doy"],
        lead_hours=0,
        earth_engine=[AE, TREES],
        stations=NOAA,
        can_hold_out_year=len(cfg["years"]) > 1,
        all_days=cfg["days"] == list(range(1, 32)),
    )


def required_files(p, sites):
    names = {
        "plan.json",
        "sources.json",
        "collection.jsonl",
        "sites.json",
        "splits.json",
        "selection.json",
        "methods.md",
        "scripts.json",
        "model-source.zip",
        "ghcnd-inventory.txt",
        "ghcnd-version.txt",
        "inventory.json",
    }
    names.update("model/" + a for a in p["assets"])
    for s in sites:
        names.add("stations/" + s["id"] + ".dly")
    for y in p["config"]["years"]:
        names.update([f"gee/{y}.json", f"panel/{y}.json"])
    return names


def validate(root):
    p = read(root / "plan.json")
    cfg = p["config"]
    require(plan(cfg) == p, "Unexpected experiment contract")
    sites = read(root / "sites.json")
    ids = [s["id"] for s in sites]
    require(
        len(set(ids)) == len(ids) == cfg["max_sites"]
        and len({s["block"] for s in sites}) == len(ids),
        "Bad site panel",
    )
    sources = read(root / "sources.json")
    expected = required_files(p, sites)
    require(
        set(sources) == expected - {"sources.json", "collection.jsonl"},
        "Incomplete source records",
    )
    for name, source in sources.items():
        file = root / name
        require(
            file.stat().st_size > 0 and digest(file) == source["sha256"],
            f"Changed source {name}",
        )
    check_support(review(root), cfg)
    return expected


def check_support(summary, cfg):
    for y, row in summary.items():
        for target in PRIMARY:
            probe = row["probes"][target]
            ok = (
                probe["ready"]
                if cfg["purpose"] == "spatial"
                else probe["coverage"].get("eligible", 0) >= 2
            )
            require(
                ok,
                f"Insufficient support for {target} in {y}. Inspect review before downloading or freezing.",
            )


def review(root):
    """Check actual observation support before downloading the checkpoint."""
    cfg = read(root / "plan.json")["config"]
    sites = read(root / "sites.json")
    ids = [s["id"] for s in sites]
    splits = read(root / "splits.json")
    require(splits == spatial_splits(sites, cfg["seed"]), "Spatial split mismatch")
    counts = {}
    for y in cfg["years"]:
        rows = read(root / f"panel/{y}.json")
        require([r["id"] for r in rows] == ids, "Station join mismatch")
        for r in rows:
            require(r["year"] == y, "Year mismatch")
            for key in ("point", "mean"):
                v = r[key]
                if v is not None:
                    require(
                        len(v) == 64
                        and all(math.isfinite(x) and abs(x) <= 1.001 for x in v),
                        "Bad AE vector",
                    )
            require(
                0 <= r["coverage"] <= 1
                and (r["coverage"] > 0) == (r["mean"] is not None),
                "Bad AE coverage",
            )
            require(
                r["canopy_pct"] is None or 0 <= r["canopy_pct"] <= 100, "Bad canopy"
            )
        counts[y] = dict(
            probes=support(sites, rows, splits),
            complete_all=sum(
                r["coverage"] >= DESIGN["minimum_ae_coverage"]
                and all(r[key] is not None for key in TARGETS)
                for r in rows
            ),
        )
    return counts


def files(root):
    names = set()
    for f in root.rglob("*"):
        require(not f.is_symlink(), f"Symlink in release: {f}")
        if f.is_file():
            names.add(f.relative_to(root).as_posix())
    return names


def freeze(root):
    require(not (root / "manifest.json").exists(), "Already frozen")
    expected = validate(root)
    require(files(root) == expected, "Unexpected or missing bundle files")
    sources = read(root / "sources.json")
    entries = {
        name: dict(
            bytes=(root / name).stat().st_size,
            sha256=sources[name]["sha256"] if name in sources else digest(root / name),
        )
        for name in expected
    }
    write(
        root / "manifest.json",
        dict(version=read(root / "plan.json")["config"]["version"], files=entries),
    )
    return digest(root / "manifest.json")


def open_bundle(root, pin):
    """Only public entry for future ML jobs. No implicit downloads or cache lookup."""
    root = Path(root)
    manifest = root / "manifest.json"
    require(digest(manifest) == pin, "Wrong manifest digest")
    entries = read(manifest)["files"]
    require(
        files(root) == set(entries) | {"manifest.json"}, "Unexpected or missing files"
    )
    for name, meta in entries.items():
        file = root / name
        require(
            file.stat().st_size == meta["bytes"] and digest(file) == meta["sha256"],
            f"Integrity failure: {name}",
        )
    return dict(
        root=root,
        model=root / "model",
        plan=read(root / "plan.json"),
        sites=read(root / "sites.json"),
        splits=read(root / "splits.json"),
        panels={int(f.stem): read(f) for f in sorted((root / "panel").glob("*.json"))},
    )


def audit(root, pin):
    """Export a reviewable provenance record without payloads or absolute paths."""
    open_bundle(root, pin)
    return dict(
        manifest_sha256=pin,
        manifest=read(root / "manifest.json"),
        plan=read(root / "plan.json"),
        paired_counts=review(root),
        methods=(root / "methods.md").read_text(),
        station_version=(root / "ghcnd-version.txt").read_text().strip(),
        sources=read(root / "sources.json"),
        scripts=read(root / "scripts.json"),
        inventory=read(root / "inventory.json"),
        selection=read(root / "selection.json"),
        events=[
            json.loads(line)
            for line in (root / "collection.jsonl").read_text().splitlines()
        ],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "action", choices=["plan", "review", "freeze", "verify", "audit"]
    )
    parser.add_argument("path", type=Path)
    parser.add_argument("--sha256")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.action in ("verify", "audit") and not args.sha256:
        parser.error("Supply the independently saved --sha256")
    if args.action == "audit":
        if (
            not args.output
            or args.output.exists()
            or args.output.resolve().is_relative_to(args.path.resolve())
        ):
            parser.error("Use a new --output path outside the dataset")
        report = audit(args.path, args.sha256)
        with args.output.open("x") as f:
            json.dump(report, f, indent=2, sort_keys=True)
            f.write("\n")
    elif args.action == "plan":
        print(json.dumps(plan(read(args.path)), indent=2))
    elif args.action == "review":
        print(json.dumps(review(args.path), indent=2))
    elif args.action == "freeze":
        print(freeze(args.path))
    else:
        bundle = open_bundle(args.path, args.sha256)
        print("Verified", len(bundle["sites"]), "sites for", list(bundle["panels"]))
