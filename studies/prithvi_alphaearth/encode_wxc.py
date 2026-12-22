import numpy as np
import pandas as pd
import torch, yaml
from probes_wxc import indices

SUR = "EFLUX GWETROOT HFLUX LAI LWGAB LWGEM LWTUP PS QV2M SLP SWGNT SWTNT T2M TQI TQL TQV TS U10M V10M Z0M".split()
STATIC = "FRACI FRLAND FROCEAN PHIS".split()
VERT = "CLOUD H OMEGA PL QI QL QV T U V".split()
LEVELS = list(map(float, [34, 39, 41, 43, 44, 45, 48, 51, 53, 56, 63, 68, 71, 72]))
WEATHER = "T2M QV2M PS U10M V10M".split()


def setup(root):
    from PrithviWxC.dataloaders import merra2 as m
    from PrithviWxC.model import PrithviWxC

    d = root / "merra-2"
    c = root / "climatology"
    dataset = m.Merra2Dataset(
        ("2020-01-01", "2020-12-31"),
        [0],
        [-6],
        d,
        d,
        c,
        c,
        SUR,
        STATIC,
        VERT,
        LEVELS,
        positional_encoding="fourier",
    )
    mu, sigma = m.input_scalers(
        SUR, VERT, LEVELS, c / "musigma_surface.nc", c / "musigma_vertical.nc"
    )
    sm, ss = m.static_input_scalers(c / "musigma_surface.nc", STATIC)
    scale = m.output_scalers(
        SUR,
        VERT,
        LEVELS,
        c / "anomaly_variance_surface.nc",
        c / "anomaly_variance_vertical.nc",
    )
    params = yaml.safe_load((root / "config.yaml").read_text())["params"]
    keys = "in_channels input_size_time in_channels_static input_scalers_epsilon static_input_scalers_epsilon n_lats_px n_lons_px patch_size_px mask_unit_size_px embed_dim n_blocks_encoder n_blocks_decoder mlp_multiplier n_heads dropout drop_path parameter_dropout".split()
    args = dict(
        input_scalers_mu=mu,
        input_scalers_sigma=sigma,
        static_input_scalers_mu=sm,
        static_input_scalers_sigma=ss,
        output_scalers=scale**0.5,
        mask_ratio_inputs=0.0,
        mask_ratio_targets=0.0,
        residual="climate",
        masking_mode="global",
        encoder_shifting=True,
        decoder_shifting=True,
        positional_encoding="fourier",
        checkpoint_encoder=[],
        checkpoint_decoder=[],
        **{k: params[k] for k in keys},
    )
    return dataset, PrithviWxC, args


def inputs(ds, pair, rc):
    from PrithviWxC.dataloaders.merra2 import preproc

    day, start, end, doy = pair
    t = pd.Timestamp(day) + pd.Timedelta(hours=end)
    if end - start != 6 or min(t.dayofyear, 365) != doy:
        raise ValueError(pair)
    batch = preproc(
        [ds.get_data(t, -6, 0)], dict(level=[0, 0], lat=[0, -1], lon=[0, 0])
    )
    x = batch["x"]
    if x.shape != (1, 2, 160, 360, 576) or not torch.isfinite(x).all():
        raise ValueError("inputs")
    if (x.abs() >= 1e14).any() or any(
        not torch.isfinite(batch[k]).all() for k in ("climate", "static")
    ):
        raise ValueError("missing meteorological inputs")
    fields = (
        x[0, :, [SUR.index(v) for v in WEATHER]]
        .reshape(2, 5, 180, 2, 288, 2)
        .mean((3, 5))
        .numpy()
    )
    return batch, fields[:, :, rc[:, 0], rc[:, 1]].transpose(0, 2, 1)


class EncoderDone(Exception):
    pass


@torch.inference_mode()
def encode(model, batch, rc):
    # Capture the actual zero-mask permutation. Even numbers of window shifts cancel.
    generate = model.generate_mask
    saved = []

    def mask(shape):
        masked, order = generate(shape)
        if masked.numel():
            raise ValueError("unexpected mask")
        saved.append(indices(rc, order[0].cpu().numpy()))
        return masked, order

    outputs = []

    def hook(module, args, y):
        if y.shape != (1, 216, 240, model.embed_dim):
            raise ValueError(y.shape)
        g, l = saved[0]
        outputs.append(y[0, g, l].float().cpu().numpy())
        if module is model.encoder:
            raise EncoderDone

    blocks = model.encoder.lgl_block.transformers
    if len(blocks) != 25:
        raise ValueError(len(blocks))
    handles = [
        layer.register_forward_hook(hook)
        for layer in (blocks[0], blocks[12], model.encoder)
    ]
    model.generate_mask = mask
    try:
        torch.manual_seed(42)
        model(
            {
                k: v.to(next(model.parameters()).device) if torch.is_tensor(v) else v
                for k, v in batch.items()
            }
        )
    except EncoderDone:
        pass
    finally:
        model.generate_mask = generate
        for h in handles:
            h.remove()
    result = np.stack(outputs)
    if len(outputs) != 3 or not np.isfinite(result).all():
        raise ValueError("encoder outputs")
    return result
