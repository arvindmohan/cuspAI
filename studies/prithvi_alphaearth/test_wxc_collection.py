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
            args.action = "collect"
            collect.run(args)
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
