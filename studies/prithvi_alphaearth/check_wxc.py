"""CPU checks against the pinned NASA code. No model inference or API calls."""

import sys, tempfile, zipfile
from pathlib import Path
import numpy as np
import torch
from encode_wxc import setup, inputs, encode
from probes_wxc import lookup, indices
from offline_wxc import read, digest


def geometry(model):
    # Encode the patch ID into each 2x2 footprint, append the cropped latitude row.
    grid = torch.arange(180 * 288).reshape(180, 288)
    raw = torch.nn.functional.pad(
        grid.repeat_interleave(2, 0).repeat_interleave(2, 1), (0, 0, 0, 1), value=-1
    )
    patches = raw[:-1:2, ::2].reshape(1, 1, 180, 288)
    from types import SimpleNamespace

    tiny = SimpleNamespace(
        embed_dim=1,
        global_shape_mu=model.global_shape_mu,
        local_shape_mu=model.local_shape_mu,
    )
    windows = type(model).to_patching(tiny, patches)
    _, order = model.generate_mask((1, 216))
    x = torch.gather(windows, 1, order[:, :, None, None].expand_as(windows))
    coords = np.indices(grid.shape).reshape(2, -1).T
    g, l = indices(coords, order[0].numpy())
    shift = model.encoder.lgl_block.shifter
    shift.reset()
    for i in range(13):
        if i in (0, 6, 12):
            torch.testing.assert_close(x[0, g, l, 0], grid.flatten())
        if i < 12:
            x, _ = shift(x.transpose(1, 2))
            x = x.transpose(1, 2)
    print("All 51840 patch IDs restored at all three hooks")


def check(root, folder, weights=True):
    records = read(root / "sources.json")
    archive = root / "model-source.zip"
    if digest(archive) != records[archive.name]["sha256"]:
        raise ValueError("source")
    with zipfile.ZipFile(archive) as z:
        z.extractall(folder)
    sys.path.insert(0, str(next(folder.glob("*/PrithviWxC")).parent))
    data, cls, args = setup(root / "model")
    rc = lookup(read(root / "sites.json"), data.lats, data.lons)
    print("unique patches", len(np.unique(rc, axis=0)))
    small = cls(**dict(args, embed_dim=32, n_heads=2))
    geometry(small)
    batch, w = inputs(data, read(root / "plan.json")["schedule"][0], rc)
    small.eval()
    first = encode(small, batch, rc)
    np.testing.assert_allclose(first, encode(small, batch, rc), rtol=1e-4, atol=1e-5)
    print("Random width-32 CPU encoder repeat", first.shape, flush=True)
    if weights:
        path = root / "model/prithvi.wxc.2300m.v1.pt"
        if (
            records["model/" + path.name]["sha256"]
            != read(root / "inventory.json")[path.name]["sha256"]
        ):
            raise ValueError("checkpoint")
        state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        with torch.device("meta"):
            model = cls(**args)
        print(
            model.load_state_dict(
                state.get("model_state", state), strict=True, assign=True
            )
        )


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        check(Path(sys.argv[1]), Path(tmp), "--geometry-only" not in sys.argv)
