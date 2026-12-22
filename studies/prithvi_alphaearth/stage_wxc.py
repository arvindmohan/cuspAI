"""Cache pinned files independently. Import into an unsealed observation collection."""

import sys
from pathlib import Path
from shutil import copyfile
from collect_wxc import Collector, ARCHIVE, HERE
from offline_wxc import read, review, check_support, digest
from zipfile import ZipFile


def stage(cache, dest=None):
    inv = read(cache / "inventory.json")
    if dest:
        for script, expected in read(cache / "scripts.json").items():
            if digest(HERE / script) != expected:
                raise ValueError(script)
        if digest(dest / "methods.md") != digest(HERE / "COLLECTION.md"):
            raise ValueError("methods")
        for key in ("inventory", "plan", "scripts"):
            if read(cache / f"{key}.json") != read(dest / f"{key}.json"):
                raise ValueError(key)
        check_support(review(dest), read(dest / "plan.json")["config"])
    c = Collector(dest or cache)
    errors = []
    files = {"model-source.zip": dict(origin=ARCHIVE)}
    files.update({"model/" + k: v for k, v in inv.items()})
    for name, meta in files.items():
        url = meta["origin"]
        sha, size = meta.get("sha256"), meta.get("bytes")
        print(name, flush=True)
        if dest:
            record = read(cache / "sources.json")[name]
            if record["origin"] != url or record["sha256"] != (sha or record["sha256"]):
                raise ValueError(name)
            path = c.save(
                name,
                url,
                lambda tmp: copyfile(cache / name, tmp),
                record["sha256"],
                size,
            )
            c.event("import", name=name, upstream=record)
        else:
            try:
                path = c.fetch(name, url, sha, size)
            except (OSError, ValueError) as e:
                errors.append((name, type(e).__name__))
                continue
        if name.endswith(".zip"):
            with ZipFile(path) as z:
                if z.testzip() or not any(
                    n.endswith("/PrithviWxC/model.py") for n in z.namelist()
                ):
                    raise ValueError(name)
    if errors:
        raise RuntimeError(errors)
    c.event("complete", stage="model" if dest else "cache")


if __name__ == "__main__":
    stage(*map(Path, sys.argv[1:]))
