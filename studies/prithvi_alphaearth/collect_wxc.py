"""Connected collection only. Never import from analysis."""

import argparse
import calendar
import datetime as dt
import hashlib
import importlib.metadata
import json
import math
import platform
import re
import shutil
import time
import urllib.request
import zipfile
from pathlib import Path
from design_wxc import spatial_splits, TARGETS
from offline_wxc import (
    MODEL,
    REV,
    CODE,
    AE,
    TREES,
    NOAA,
    BANDS,
    read,
    write,
    digest,
    plan,
    require,
)

HERE = Path(__file__).resolve().parent
INDEX = f"https://huggingface.co/api/models/{MODEL}/revision/{REV}?blobs=true"
BASE = f"https://huggingface.co/{MODEL}/resolve/{REV}/"
ARCHIVE = f"https://codeload.github.com/NASA-IMPACT/Prithvi-WxC/zip/{CODE}"


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def inventory(p, metadata, extra):
    require(metadata["sha"] == REV, "Wrong upstream revision")
    upstream = {x["rfilename"]: x for x in metadata["siblings"]}
    out = {}
    missing = []
    for a in p["assets"]:
        if a in extra:
            m = extra[a]
            require(
                a.startswith("merra-2/")
                and all(
                    m.get(k)
                    for k in ["citation", "version", "license", "processing", "sha256"]
                )
                and re.fullmatch("[0-9a-f]{64}", m["sha256"]),
                "Incomplete staged data provenance",
            )
            out[a] = dict(m, origin="staged")
        elif a in upstream:
            x = upstream[a]
            out[a] = dict(
                origin=BASE + a, bytes=x["size"], sha256=x.get("lfs", {}).get("sha256")
            )
        else:
            missing.append(a)
    require(not missing, f"{len(missing)} missing assets, first ten: {missing[:10]}")
    require(set(extra) <= set(out), "Unused staged assets")
    return out


def select_sites(path, cfg):
    # Select by reported element availability and coordinates, never outcome values.
    stations = {}
    for line in path.read_text().splitlines():
        sid, lat, lon, var, start, end = line.split()
        if (
            var not in ("TMAX", "SNWD")
            or int(start) > min(cfg["years"])
            or int(end) < max(cfg["years"])
        ):
            continue
        lat, lon = float(lat), float(lon)
        block = f"{math.floor(lat/5)}_{math.floor(lon/5)}"
        s = stations.setdefault(
            sid, dict(id=sid, lat=lat, lon=lon, block=block, elements=[])
        )
        require(
            (s["lat"], s["lon"]) == (lat, lon)
            and re.fullmatch("[A-Za-z0-9_-]{11}", sid),
            "Invalid inventory",
        )
        s["elements"].append(var)

    def rank(value):
        return hashlib.sha256(f"{cfg['seed']}:{value}".encode()).hexdigest()

    blocks = {}
    for s in sorted(
        stations.values(), key=lambda s: (-len(s["elements"]), rank(s["id"]))
    ):
        if "TMAX" in s["elements"]:
            blocks.setdefault(s["block"], s)
    chosen = [blocks[b] for b in sorted(blocks, key=rank)[: cfg["max_sites"]]]
    require(len(chosen) == cfg["max_sites"], "Not enough geographic blocks")
    return chosen, dict(
        eligible_blocks=len(blocks),
        selected=len(chosen),
        inventory_candidates=len(stations),
    )


def targets(path, sid, year):
    valid = {"TMAX": {}, "SNWD": {}}
    for line in path.read_text().splitlines():
        require(line[:11] == sid, "Wrong station file")
        element = line[17:21]
        if line[11:15] != str(year) or element not in valid:
            continue
        month = int(line[15:17])
        for i in range(calendar.monthrange(year, month)[1]):
            field = line[21 + 8 * i : 29 + 8 * i]
            v = int(field[:5])
            if v == -9999 or field[6] != " " or (element == "SNWD" and v < 0):
                continue
            key = (month, i + 1)
            require(key not in valid[element], "Duplicate station day")
            valid[element][key] = v
    t, s = valid["TMAX"], valid["SNWD"]
    n = 365 + calendar.isleap(year)
    # Avoid a seasonally biased estimate when observations are clustered.
    monthly = [[v for (month, _), v in t.items() if month == m] for m in range(1, 13)]
    enough = len(t) >= 0.95 * n and all(
        len(v) >= 0.8 * calendar.monthrange(year, m)[1]
        for m, v in enumerate(monthly, 1)
    )
    means = [sum(v) / len(v) / 10 for v in monthly] if enough else []
    return dict(
        tmax_by_month_n=[len(v) for v in monthly],
        mean_tmax_c=sum(t.values()) / (10 * len(t)) if enough else None,
        tmax_range_c=max(means) - min(means) if enough else None,
        tmax_c=max(t.values()) / 10 if len(t) >= 0.95 * n else None,
        snow_days=sum(v > 0 for v in s.values()) if len(s) >= 0.95 * n else None,
        tmax_n=len(t),
        snow_n=len(s),
    )


def gee(sites, y, project):
    import ee
    import pyproj

    ee.Initialize(project=project)

    def annual(name):
        return (
            ee.ImageCollection(name)
            .filterDate(f"{y}-01-01", f"{y+1}-01-01")
            .sort("system:index")
        )

    trees = annual(TREES)
    require(trees.size().getInfo() == 1, "Expected one MOD44B image")
    tree = trees.first()
    cover = tree.select("Percent_Tree_Cover")
    cover = cover.updateMask(
        cover.lte(100).And(cover.gte(0)).And(tree.select("Quality").bitCount().lte(2))
    ).rename("canopy")
    ae = annual(AE).select(BANDS).mosaic()
    coverage = ae.mask().reduce(ee.Reducer.min()).unmask(0, False).rename("coverage")
    ae = ae.updateMask(coverage)
    data = {}
    for start in range(0, len(sites), 16):
        batch = sites[start : start + 16]

        def reduce(image, radius, scale):
            features = []
            for s in batch:
                geom = ee.Geometry.Point([s["lon"], s["lat"]])
                features.append(
                    ee.Feature(
                        geom.buffer(radius) if radius else geom, {"sid": s["id"]}
                    )
                )
            result = image.reduceRegions(
                collection=ee.FeatureCollection(features),
                reducer=ee.Reducer.mean(),
                crs=pyproj.CRS(6933).to_wkt("WKT1_GDAL"),
                scale=scale,
                tileScale=4,
            ).getInfo()
            rows = {f["properties"]["sid"]: f["properties"] for f in result["features"]}
            require(set(rows) == {s["id"] for s in batch}, "EE site mismatch")
            return rows

        points = reduce(ae, 0, 10)
        means = reduce(ae.addBands(coverage), 500, 10)
        canopy = reduce(cover, 500, 250)

        def vector(row):
            vals = [row.get(b) for b in BANDS]
            require(all(v is None for v in vals) or None not in vals, "Partial vector")
            return None if vals[0] is None else vals

        for sid in means:
            data[sid] = dict(
                point=vector(points[sid]),
                mean=vector(means[sid]),
                coverage=means[sid]["coverage"],
                canopy_pct=canopy[sid].get("mean"),
            )
    return dict(year=y, tree_image=tree.get("system:index").getInfo(), rows=data)


class Collector:
    def __init__(self, root):
        self.root = root
        require(not (root / "manifest.json").exists(), "Frozen release")
        root.mkdir(parents=True, exist_ok=True)
        self.records = root / "sources.json"
        self.sources = read(self.records) if self.records.exists() else {}
        self.event(
            "start",
            python=platform.python_version(),
            collector=digest(HERE / "collect_wxc.py"),
            contract=digest(HERE / "offline_wxc.py"),
        )

    def event(self, event, **info):
        with (self.root / "collection.jsonl").open("a") as f:
            print(json.dumps(dict(time=now(), event=event, **info)), file=f)

    def save(self, name, origin, produce, sha=None, size=None):
        dest = self.root / name
        if name in self.sources:
            old = self.sources[name]
            require(
                old["origin"] == origin
                and digest(dest) == old["sha256"]
                and (not sha or sha == old["sha256"]),
                f"Conflicting {name}",
            )
            return dest
        require(not dest.exists(), f"Untracked file {name}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix + ".partial")
        self.event("begin", name=name, origin=origin)
        try:
            produce(tmp)
            actual = digest(tmp)
            require(
                tmp.stat().st_size > 0
                and (not size or size == tmp.stat().st_size)
                and (not sha or actual == sha),
                f"Invalid download {name}",
            )
            tmp.replace(dest)
            self.sources[name] = dict(
                origin=origin, sha256=actual, utc=now(), bytes=dest.stat().st_size
            )
            write(self.records, self.sources)
            self.event("saved", name=name, sha256=actual)
        except Exception as exc:
            self.event("failure", name=name, error=type(exc).__name__)
            raise
        return dest

    def fetch(self, name, url, sha=None, size=None):
        def download(tmp):
            for attempt in range(3):
                try:
                    with (
                        urllib.request.urlopen(url, timeout=180) as response,
                        tmp.open("wb") as out,
                    ):
                        shutil.copyfileobj(response, out, 1 << 20)
                        length = response.headers.get("Content-Length")
                        if length and out.tell() != int(length):
                            raise OSError("Incomplete transfer")
                    return
                except OSError as e:
                    self.event(
                        "transfer_error",
                        name=name,
                        error=type(e).__name__,
                        attempt=attempt + 1,
                    )
                    if attempt == 2:
                        raise
                    time.sleep(2**attempt)

        return self.save(name, url, download, sha, size)

    def record(self, name, value):
        path = self.save(name, "derived", lambda dest: write(dest, value))
        require(read(path) == value, "Changed " + name + " requires a new directory")


def run(args):
    p = plan(read(args.config))
    cfg = p["config"]
    extra = read(args.staged / "provenance.json") if args.staged else {}
    c = Collector(args.root)
    c.record(
        "scripts.json",
        {
            f: digest(HERE / f)
            for f in (
                "collect_wxc.py",
                "offline_wxc.py",
                "design_wxc.py",
                "requirements-collect.txt",
            )
        },
    )
    c.record("plan.json", p)
    c.save(
        "methods.md",
        "COLLECTION.md",
        lambda path: shutil.copyfile(HERE / "COLLECTION.md", path),
        digest(HERE / "COLLECTION.md"),
    )
    if args.action == "inventory":
        with urllib.request.urlopen(INDEX, timeout=60) as response:
            inv = inventory(p, json.load(response), extra)
        c.record("inventory.json", inv)
    else:
        inv = read(args.root / "inventory.json")
        c.record("inventory.json", inv)
        require(
            {k: v for k, v in inv.items() if v["origin"] == "staged"}
            == {k: dict(v, origin="staged") for k, v in extra.items()},
            "Staging mismatch",
        )
    for a, m in inv.items():
        if m["origin"] == "staged":
            require(digest(args.staged / a) == m["sha256"], f"Invalid staged {a}")
    total = sum(
        m["bytes"] if m["origin"] != "staged" else (args.staged / a).stat().st_size
        for a, m in inv.items()
    )
    print(len(inv), "model assets,", total, "bytes, excluding code, stations and EE")
    c.fetch("ghcnd-version.txt", NOAA + "ghcnd-version.txt")
    sites, counts = select_sites(
        c.fetch("ghcnd-inventory.txt", NOAA + "ghcnd-inventory.txt"), cfg
    )
    c.record("selection.json", counts)
    c.record("sites.json", sites)
    c.record("splits.json", spatial_splits(sites, cfg["seed"]))
    print(counts)
    if args.action == "inventory":
        return
    if args.action in ("collect", "observations"):
        require(args.project, "Supply --project")
        for s in sites:
            filename = s["id"] + ".dly"
            c.fetch("stations/" + filename, NOAA + "all/" + filename)
        for year in cfg["years"]:

            def request_year(dest):
                c.event(
                    "earth_engine",
                    year=year,
                    sdk=importlib.metadata.version("earthengine-api"),
                    pyproj=importlib.metadata.version("pyproj"),
                )
                write(dest, gee(sites, year, args.project))

            result = read(
                c.save(
                    f"gee/{year}.json",
                    AE + " + " + TREES,
                    request_year,
                )
            )
            panel = [
                dict(
                    id=s["id"],
                    year=year,
                    **result["rows"][s["id"]],
                    **targets(
                        args.root / "stations" / (s["id"] + ".dly"), s["id"], year
                    ),
                )
                for s in sites
            ]
            c.record(f"panel/{year}.json", panel)
            c.event(
                "paired_counts",
                year=year,
                **{
                    k: sum(r["mean"] is not None and r[k] is not None for r in panel)
                    for k in TARGETS
                },
            )
    if args.action in ("collect", "model"):
        from offline_wxc import review, check_support

        summary = review(args.root)
        print(json.dumps(summary, indent=2))
        check_support(summary, cfg)
        archive = c.fetch("model-source.zip", ARCHIVE)
        with zipfile.ZipFile(archive) as z:
            require(
                any(n.endswith("/PrithviWxC/model.py") for n in z.namelist())
                and z.testzip() is None,
                "Bad source archive",
            )
        for a, m in inv.items():
            if m["origin"] == "staged":
                c.save(
                    "model/" + a,
                    "staged",
                    lambda dest: shutil.copyfile(args.staged / a, dest),
                    m["sha256"],
                )
            else:
                c.fetch("model/" + a, m["origin"], m["sha256"], m["bytes"])
    c.event("complete", stage=args.action)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "action", choices=["inventory", "observations", "model", "collect"]
    )
    parser.add_argument("config", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("--project")
    parser.add_argument("--staged", type=Path)
    args = parser.parse_args()
    try:
        run(args)
    except Exception as error:
        # Provider exceptions may contain signed URLs or private project details.
        if args.root.is_dir() and not (args.root / "manifest.json").exists():
            with (args.root / "collection.jsonl").open("a") as log:
                print(
                    json.dumps(
                        dict(
                            time=now(),
                            event="failed_stage",
                            stage=args.action,
                            error=type(error).__name__,
                        )
                    ),
                    file=log,
                )
        raise
