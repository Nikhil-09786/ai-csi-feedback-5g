"""Generate 3GPP TR 38.901 downlink channels with Sionna and save them.

Each sample is one UE's channel at ``num_reports`` CSI report instants spaced
``report_period_s`` apart, evaluated at each subband's centre frequency:

    H[sample, report, subband, ue_antenna, gnb_port]   (complex64)

The gNB port axis is ordered [polarization 1 (16 ports), polarization 2
(16 ports)], each in row-major order over the 4 x 4 panel, which is the order
the codebook baseline assumes (checked in tests). Path loss and shadow fading
are disabled because CSI feedback only needs the channel's direction, and each
sample is normalized to unit average power per entry at report 0.

Run ``python -m csi_fb.dataset`` to create every split under ``data/``.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from sionna.phy.channel import (
    cir_to_ofdm_channel,
    gen_single_sector_topology,
    subcarrier_frequencies,
)
from sionna.phy.channel.tr38901 import RMa, UMa, UMi, PanelArray

from .config import CONFIG, SystemConfig

KMH = 1.0 / 3.6

# name: (scenario, number of sequences, min speed km/h, max speed km/h, seed)
SPLITS = {
    "uma_train": ("uma", 16000, 0.0, 60.0, 1),
    "uma_test": ("uma", 2000, 0.0, 60.0, 2),
    "umi_test": ("umi", 2000, 0.0, 60.0, 3),
    "uma_30kmh": ("uma", 2000, 30.0, 30.0, 4),
    "uma_60kmh": ("uma", 2000, 60.0, 60.0, 5),
    "uma_90kmh": ("uma", 2000, 90.0, 90.0, 6),
    # Rural macro: never used for training by any model (unseen scenario).
    "rma_test": ("rma", 2000, 0.0, 60.0, 7),
}


def make_arrays(cfg: SystemConfig = CONFIG, device: str = "cpu"):
    bs = PanelArray(
        num_rows_per_panel=cfg.bs_rows,
        num_cols_per_panel=cfg.bs_cols,
        polarization="dual",
        polarization_type="cross",
        antenna_pattern="38.901",
        carrier_frequency=cfg.carrier_frequency_hz,
        device=device,
    )
    ue = PanelArray(
        num_rows_per_panel=cfg.ue_rows,
        num_cols_per_panel=cfg.ue_cols,
        polarization="dual",
        polarization_type="cross",
        antenna_pattern="omni",
        carrier_frequency=cfg.carrier_frequency_hz,
        device=device,
    )
    return bs, ue


def port_permutation(bs_array) -> torch.Tensor:
    """Indices that reorder Sionna's ports to [pol1 row-major, pol2 row-major]."""
    pos = bs_array.ant_pos.detach().cpu()  # [num_ant, 3]; y horizontal, z vertical
    pol1 = torch.as_tensor(bs_array.ant_ind_pol1).cpu()
    pol2 = torch.as_tensor(bs_array.ant_ind_pol2).cpu()

    def row_major(indices):
        p = pos[indices]
        # rows: top to bottom (descending z); columns: left to right (ascending y)
        order = sorted(
            range(len(indices)),
            key=lambda k: (-round(float(p[k, 2]), 6), round(float(p[k, 1]), 6)),
        )
        return indices[torch.tensor(order)]

    return torch.cat([row_major(pol1), row_major(pol2)])


def subband_frequencies(cfg: SystemConfig = CONFIG, device: str = "cpu"):
    f = subcarrier_frequencies(cfg.num_prbs * 12, cfg.subcarrier_spacing_hz, device=device)
    sc_per_sb = 12 * cfg.prbs_per_subband
    centres = torch.arange(cfg.num_subbands) * sc_per_sb + sc_per_sb // 2
    return f[centres]


def generate_split(
    scenario: str,
    num_sequences: int,
    min_kmh: float,
    max_kmh: float,
    seed: int,
    cfg: SystemConfig = CONFIG,
    batch_size: int = 100,
    device: str = "cpu",
) -> np.ndarray:
    torch.manual_seed(seed)
    bs, ue = make_arrays(cfg, device)
    perm = port_permutation(bs).to(device)
    model_cls = {"uma": UMa, "umi": UMi, "rma": RMa}[scenario]
    # RMa has no outdoor-to-indoor model argument (all UEs are outdoor here).
    o2i = () if scenario == "rma" else ("low",)
    channel = model_cls(
        cfg.carrier_frequency_hz,
        *o2i,
        ue,
        bs,
        "downlink",
        enable_pathloss=False,
        enable_shadow_fading=False,
        device=device,
    )
    freqs = subband_frequencies(cfg, device)
    out = np.empty(
        (
            num_sequences,
            cfg.num_reports,
            cfg.num_subbands,
            cfg.num_ue_antennas,
            cfg.num_ports,
        ),
        dtype=np.complex64,
    )
    done = 0
    while done < num_sequences:
        topology = gen_single_sector_topology(
            batch_size,
            1,
            scenario,
            indoor_probability=0.0,
            min_ut_velocity=min_kmh * KMH,
            max_ut_velocity=max_kmh * KMH,
            device=device,
        )
        channel.set_topology(*topology)
        a, tau = channel(cfg.num_reports, 1.0 / cfg.report_period_s)
        # [batch, rx=1, rx_ant, tx=1, tx_ant, time, freq]
        h = cir_to_ofdm_channel(freqs, a, tau, normalize=False)
        h = h[:, 0, :, 0].permute(0, 3, 4, 1, 2)  # [batch, time, freq, rx_ant, tx_ant]
        h = h[..., perm]
        power = h[:, :1].abs().pow(2).mean(dim=(2, 3, 4), keepdim=True)
        h = h / power.clamp_min(1e-30).sqrt()
        take = min(batch_size, num_sequences - done)
        out[done : done + take] = h[:take].cpu().numpy()
        done += take
    return out


# Extra training data for the autoencoder only: precoders (not raw H) at
# reports 0 and 3 of each sequence, to keep the file small.
EXTRA_PRECODER_SPLIT = ("uma", 96000, 0.0, 60.0, 21)
# UMi users for mixed-scenario training (seeds differ from umi_test).
EXTRA_PRECODER_SPLIT_UMI = ("umi", 96000, 0.0, 60.0, 31)


def generate_extra_precoders(
    out: Path,
    chunk: int = 8000,
    split=EXTRA_PRECODER_SPLIT,
    name="uma_train_extra_precoders",
    scale: float = 1.0,
) -> None:
    from .metrics import dominant_eigenvectors

    scenario, n, lo, hi, seed = split
    n = max(chunk, int(n * scale))
    parts = []
    for k in range(n // chunk):
        h = torch.from_numpy(generate_split(scenario, chunk, lo, hi, seed * 1000 + k))
        parts.append(dominant_eigenvectors(h[:, [0, 3]]).reshape(-1, *h.shape[2:3], h.shape[-1]).numpy())
    v = np.concatenate(parts)
    np.save(out / f"{name}.npy", v)
    print(f"{name}: {v.shape}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="data")
    parser.add_argument("--splits", nargs="*", default=list(SPLITS))
    parser.add_argument("--scale", type=float, default=1.0, help="shrink for smoke tests")
    parser.add_argument("--extra-precoders", action="store_true",
                        help="also generate the extra autoencoder training set")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = {"config": CONFIG.__dict__, "splits": {}}
    for name in args.splits:
        scenario, n, lo, hi, seed = SPLITS[name]
        n = max(100, int(n * args.scale))
        start = time.time()
        h = generate_split(scenario, n, lo, hi, seed)
        np.save(out / f"{name}.npy", h)
        meta["splits"][name] = {
            "scenario": scenario,
            "sequences": n,
            "speed_kmh": [lo, hi],
            "seed": seed,
            "shape": list(h.shape),
        }
        print(f"{name}: {h.shape} in {time.time() - start:.0f} s", flush=True)
    if args.extra_precoders:
        for split, name in (
            (EXTRA_PRECODER_SPLIT, "uma_train_extra_precoders"),
            (EXTRA_PRECODER_SPLIT_UMI, "umi_train_extra_precoders"),
        ):
            generate_extra_precoders(out, split=split, name=name, scale=args.scale)
            scenario, n, lo, hi, seed = split
            meta["splits"][name] = {
                "scenario": scenario, "sequences": n, "speed_kmh": [lo, hi],
                "seed": f"{seed}*1000 + chunk index", "reports": [0, 3],
            }
    with (out / "metadata.json").open("w") as f:
        json.dump(meta, f, indent=2)


if __name__ == "__main__":
    main()
