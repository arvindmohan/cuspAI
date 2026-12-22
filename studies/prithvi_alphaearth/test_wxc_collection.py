"""Run from this directory with python -m unittest. No credentials or network."""

import hashlib
import io
import json
import shutil
import tempfile
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import collect_wxc as collect
from offline_wxc import audit, REV, WEIGHTS, freeze, open_bundle, plan, read, write

IDS = ["US10adam056", "CAN08204190"]


def daily(sid):
    return "".join(
        f"{sid}2020{month:02}{var}" + f"{value:5}   " * 31 + "\n"
        for month in range(1, 13)
        for var, value in [("TMAX", 205), ("SNWD", 3)]
    )


class Tests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        self.cfg = dict(read(collect.HERE / "pilot.json"), max_sites=2)
        self.p = plan(self.cfg)

    def test_schedule_and_missing_pressure(self):
        self.assertEqual(len(self.p["assets"]), 57)
        self.assertFalse(self.p["can_hold_out_year"])
        dense = plan(dict(self.cfg, days=list(range(1, 32))))
        self.assertEqual(dense["schedule"][-1], ["2020-12-31", 0, 6, 365])
        self.assertEqual(len(dense["schedule"]), 366)
        missing = "merra-2/MERRA_pres_20200717.nc"
        meta = dict(
            sha=REV,
            siblings=[
                dict(rfilename=a, size=4) for a in dense["assets"] if a != missing
            ],
        )
        with self.assertRaisesRegex(ValueError, missing):
            collect.inventory(dense, meta, {})

    def test_observation_flags(self):
        path = self.base / "site"
        sid = IDS[0]
        path.write_text(
            daily(sid)
            .replace("  205   ", "  900 X ", 1)
            .replace("    3   ", "-9999   ", 30)
        )
        result = collect.targets(path, sid, 2020)
        self.assertEqual(result["tmax_n"], 365)
        self.assertEqual(result["tmax_c"], 20.5)
        self.assertIsNone(result["snow_days"])

    def test_checksum(self):
        c = collect.Collector(self.base)
        with self.assertRaisesRegex(ValueError, "Invalid download"):
            c.save("bad", "test", lambda f: f.write_bytes(b"bad"), "0" * 64)
        self.assertFalse((self.base / "bad").exists())

    def test_collect_move_and_verify(self):
        root = self.base / "source"
        cfg = self.base / "config.json"
        write(cfg, self.cfg)
        args = SimpleNamespace(
            root=root,
            action="inventory",
            config=cfg,
            project="secret-project",
            staged=None,
        )
        fake = b"tiny"
        siblings = [
            dict(
                rfilename=a,
                size=len(fake),
                lfs=dict(sha256=hashlib.sha256(fake).hexdigest()),
            )
            for a in self.p["assets"]
        ]
        index = "".join(f"{sid} {i*10} 5 TMAX 2001 2024\n" for i, sid in enumerate(IDS))
        archive = io.BytesIO()
        with zipfile.ZipFile(archive, "w") as z:
            z.writestr("src/PrithviWxC/model.py", "example")
        responses = {
            collect.INDEX: json.dumps(dict(sha=REV, siblings=siblings)).encode(),
            collect.ARCHIVE: archive.getvalue(),
            collect.NOAA + "ghcnd-inventory.txt": index.encode(),
            collect.NOAA + "ghcnd-version.txt": b"test",
        }
        responses.update(
            {collect.NOAA + "all/" + sid + ".dly": daily(sid).encode() for sid in IDS}
        )

        def fetch(url, timeout):
            f = io.BytesIO(fake if url.startswith(collect.BASE) else responses[url])
            f.headers = {}
            return f

        gee = dict(
            rows={
                sid: dict(point=[0.1] * 64, mean=[0.1] * 64, coverage=1, canopy_pct=40)
                for sid in IDS
            }
        )
        with (
            patch("urllib.request.urlopen", side_effect=fetch),
            patch("collect_wxc.gee", return_value=gee),
            patch("importlib.metadata.version", return_value="test"),
        ):
            collect.run(args)
            from stage_wxc import stage

            cache = self.base / "cache"
            shutil.copytree(root, cache)
            stage(cache)
            args.action = "observations"
            collect.run(args)
            with patch("urllib.request.urlopen", side_effect=AssertionError("fetch")):
                stage(cache, root)
                stage(cache, root)
            args.action = "collect"
        with (
            patch("socket.socket", side_effect=AssertionError("network")),
            patch("urllib.request.urlopen", side_effect=AssertionError("fetch")),
        ):
            collect.run(args)
            self.assertNotIn("secret-project", (root / "collection.jsonl").read_text())
            pin = freeze(root)
            moved = self.base / "hpc"
            shutil.move(root, moved)
            report = audit(moved, pin)
            self.assertEqual(report["manifest_sha256"], pin)
            self.assertNotIn("secret-project", json.dumps(report))
            self.assertNotIn(str(root), json.dumps(report))
            self.assertEqual(
                open_bundle(moved, pin)["panels"][2020][0]["snow_days"], 366
            )
            with self.assertRaises(ValueError):
                collect.Collector(moved)
            with self.assertRaises(ValueError):
                open_bundle(moved, "wrong")
            extra = moved / "unknown"
            extra.touch()
            with self.assertRaises(ValueError):
                open_bundle(moved, pin)
            extra.unlink()
            (moved / "model" / WEIGHTS).write_bytes(b"edit")
            with self.assertRaisesRegex(ValueError, "Integrity"):
                open_bundle(moved, pin)
            (moved / "model" / WEIGHTS).unlink()
            with self.assertRaises(ValueError):
                open_bundle(moved, pin)

    def test_geographic_holdouts(self):
        from design_wxc import spatial_splits, distance_km

        sites = [
            dict(id=str(i), lat=0, lon=x)
            for i, x in enumerate([179.8, -179.8, 2, 3, 44, 85, 125, -30, -65, -100])
        ]
        folds = spatial_splits(sites, 42)
        self.assertLess(distance_km(sites[0], sites[1]), 50)
        self.assertEqual(
            sorted(i for f in folds for i in f["test"]), sorted(s["id"] for s in sites)
        )
        for f in folds:
            self.assertEqual("2" in f["test"], "3" in f["test"])
            self.assertEqual(
                len(set(f["train"] + f["test"] + f["buffered"])), len(sites)
            )
            for i in f["test"]:
                for j in f["train"]:
                    self.assertGreaterEqual(
                        distance_km(sites[int(i)], sites[int(j)]), 250
                    )
        self.assertTrue(
            any("0" in f["buffered"] or "1" in f["buffered"] for f in folds)
        )

    def test_seasonal_coverage(self):
        path = self.base / "site"
        sid = IDS[0]
        data = daily(sid).replace("  205   ", "  305   ", 31)
        path.write_text(data)
        result = collect.targets(path, sid, 2020)
        self.assertAlmostEqual(result["mean_tmax_c"], 20.5 + 310 / 366)
        self.assertEqual(result["tmax_range_c"], 10)
        path.write_text(data.replace("  305   ", "-9999   ", 7))
        result = collect.targets(path, sid, 2020)
        self.assertIsNone(result["mean_tmax_c"])
        self.assertIsNone(result["tmax_range_c"])
        self.assertEqual(result["tmax_c"], 30.5)

    def test_support_by_target(self):
        from design_wxc import spatial_splits, support
        from offline_wxc import check_support

        sites = [
            dict(id=str(i), lat=-65 + 20 * (i // 18), lon=-175 + 20 * (i % 18))
            for i in range(108)
        ]
        splits = spatial_splits(sites, 42)
        rows = [
            dict(
                id=s["id"],
                mean=[0] * 64,
                coverage=1,
                mean_tmax_c=i / 2,
                canopy_pct=i % 100,
                snow_days=None,
                tmax_range_c=5,
                tmax_c=20,
            )
            for i, s in enumerate(sites)
        ]
        cfg = read(collect.HERE / "spatial.json")
        self.assertEqual(len(plan(cfg)["assets"]), 81)
        probes = support(sites, rows, splits)
        self.assertFalse(probes["snow_days"]["ready"])
        check_support({2020: dict(probes=probes)}, cfg)
        for sid in splits[0]["test"]:
            rows[int(sid)]["coverage"] = 0.1
        probes = support(sites, rows, splits)
        with self.assertRaisesRegex(ValueError, "Insufficient support"):
            check_support({2020: dict(probes=probes)}, cfg)
