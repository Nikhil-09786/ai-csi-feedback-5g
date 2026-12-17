"""Coded BLER / goodput of complete CSI pipelines (see ``linklevel.py``).

Writes ``results/link_bler.csv`` (per pipeline and SNR), ``results/link_summary.csv``
(beamforming gain, SNR for 10% BLER) and ``results/figures/link_bler.png``.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from .autoencoder import CSIAutoencoder
from .codebook import etype2, type1
from .linklevel import (
    K_INFO,
    CodedLink,
    beamforming_gain,
    mcnemar_p,
    required_snr_db,
    wilson,
)
from .metrics import dominant_eigenvectors
from .predictor import CSIPredictor, ar_per_ue, hold, make_windows

TODAY = "Hold + eType-II (243 bits)"
ETYPE2_CFG = (4, 0.5, 0.5)


def _load_ae(path: Path) -> CSIAutoencoder:
    ck = torch.load(path, weights_only=False)
    m = CSIAutoencoder(ck["latent_dim"], ck["bits_per_value"], width=ck.get("width", 512),
                       group_rotation=ck.get("group_rotation", False))
    m.load_state_dict(ck["state_dict"])
    return m.eval()


def build_precoders(h, predictor, ae, snr_db, gen, num_ues):
    """All pipelines' precoders for the first window of each UE sequence."""
    past, target = make_windows(h, snr_db, gen)
    past, target = past[:num_ues], target[:num_ues]  # window 0: one per UE
    with torch.inference_mode():
        v_hold = dominant_eigenvectors(hold(past))
        v_ar = dominant_eigenvectors(ar_per_ue(past))
        v_ai = dominant_eigenvectors(predictor(past))
        precoders = {
            "Perfect CSI (upper bound)": dominant_eigenvectors(target),
            "Hold + Type-I (32 bits)": type1(v_hold)[0],
            TODAY: etype2(v_hold, *ETYPE2_CFG)[0],
            "AR(2) prediction + eType-II (243 bits)": etype2(v_ar, *ETYPE2_CFG)[0],
            "AI prediction + eType-II (243 bits)": etype2(v_ai, *ETYPE2_CFG)[0],
            f"Hold + AI autoencoder ({ae.payload_bits} bits)": ae(v_hold),
            f"AI prediction + AI autoencoder ({ae.payload_bits} bits)": ae(v_ai),
        }
    return target, precoders


def evaluate(
    test_sets=("uma_test", "uma_30kmh"),
    snrs=(-10.0, -8.0, -6.0, -4.0, -2.0, 0.0),
    num_ues=1000,
    data_dir="data",
    art_dir="artifacts",
    out_dir="results",
    seed=2024,
) -> None:
    data_dir, art, out = Path(data_dir), Path(art_dir), Path(out_dir)
    pck = torch.load(art / "predictor.pt", weights_only=False)
    predictor = CSIPredictor()
    predictor.load_state_dict(pck["state_dict"])
    predictor.eval()
    ae = _load_ae(art / "ae_v2_192bits.pt")
    link = CodedLink()
    rows, summary = [], []
    for split in test_sets:
        h = torch.from_numpy(np.load(data_dir / f"{split}.npy"))
        target, precoders = build_precoders(
            h, predictor, ae, pck["snr_db"], torch.Generator().manual_seed(seed), num_ues
        )
        gains = {k: beamforming_gain(target, w) for k, w in precoders.items()}
        perfect_db = 10 * math.log10(gains["Perfect CSI (upper bound)"].mean().item())
        errs: dict[str, dict[float, np.ndarray]] = {k: {} for k in precoders}
        for name, g in gains.items():
            settled = False
            for i, snr in enumerate(snrs):
                if settled:  # zero errors at a lower SNR -> zero here too
                    e = np.zeros(num_ues, dtype=bool)
                    simulated = False
                else:
                    start = time.time()
                    gen = torch.Generator().manual_seed(seed * 100 + i)  # shared by pipelines
                    with torch.inference_mode():
                        e = link.block_errors(g, snr, gen).numpy()
                    simulated = True
                    settled = not e.any()
                errs[name][snr] = e
                n_err = int(e.sum())
                lo, hi = wilson(n_err, num_ues)
                rows.append({
                    "test_set": split, "pipeline": name, "snr_db": snr,
                    "block_errors": n_err, "blocks": num_ues, "bler": n_err / num_ues,
                    "bler_ci95_low": lo, "bler_ci95_high": hi,
                    "goodput_info_bits_per_codeword": K_INFO * (1 - n_err / num_ues),
                    "simulated": simulated,
                })
            print(f"{split} | {name}: " + " ".join(
                f"{s:g}dB={errs[name][s].mean():.3f}" for s in snrs), flush=True)
        for name, g in gains.items():
            gain_db = 10 * math.log10(g.mean().item())
            bl = [errs[name][s].mean() for s in snrs]
            summary.append({
                "test_set": split, "pipeline": name,
                "mean_beamforming_gain_db": gain_db,
                "gain_loss_vs_perfect_db": perfect_db - gain_db,
                "snr_for_10pct_bler_db": required_snr_db(list(snrs), bl),
            })
        # paired test of each pipeline against today's pipeline
        for r in rows:
            if r["test_set"] == split:
                r["mcnemar_p_vs_today"] = mcnemar_p(
                    errs[r["pipeline"]][r["snr_db"]], errs[TODAY][r["snr_db"]]
                )
    out.mkdir(parents=True, exist_ok=True)
    for name, data in (("link_bler.csv", rows), ("link_summary.csv", summary)):
        with (out / name).open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)
    (out / "link_metadata.json").write_text(json.dumps({
        "codeword": {"k": K_INFO, "n": 1536, "modulation": "16-QAM", "ldpc_iterations": 20},
        "ues_per_test_set": num_ues, "window": "first window (reports 0-3 -> 4) of each UE",
        "snr_definition": "per-RE SNR before beamforming gain; unit-power channel entries",
        "receiver": "2-antenna MRC with known effective channel, APP demapper",
        "etype2_config": ETYPE2_CFG, "autoencoder": "ae_v2_192bits.pt",
        "predictor": "predictor.pt", "seed": seed,
    }, indent=2))
    plot(rows, list(test_sets), out / "figures")


def plot(rows, test_sets, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    titles = {"uma_test": "UMa, 0-60 km/h", "uma_30kmh": "UMa, 30 km/h"}
    fig, axes = plt.subplots(1, len(test_sets), figsize=(6 * len(test_sets), 4.6), sharey=True)
    axes = np.atleast_1d(axes)
    names = list(dict.fromkeys(r["pipeline"] for r in rows))
    style = {
        "Perfect CSI (upper bound)": ("k", "-", "*"),
        "Hold + Type-I (32 bits)": ("tab:gray", ":", "s"),
        TODAY: ("tab:blue", "--", "o"),
        "AR(2) prediction + eType-II (243 bits)": ("tab:cyan", "-.", "v"),
        "AI prediction + eType-II (243 bits)": ("tab:red", "-", "o"),
    }
    for ax, split in zip(axes, test_sets):
        for name in names:
            sel = [r for r in rows if r["test_set"] == split and r["pipeline"] == name]
            col, ls, mk = style.get(name, ("tab:orange" if "Hold" in name else "tab:purple", "-", "^"))
            ax.plot([r["snr_db"] for r in sel], [max(r["bler"], 1e-4) for r in sel],
                    color=col, linestyle=ls, marker=mk, label=name)
        ax.axhline(0.1, color="0.6", lw=0.8)
        ax.set_yscale("log")
        ax.set_ylim(5e-4, 1.1)
        ax.set_title(f"{titles.get(split, split)}, {rows[0]['blocks']} UEs")
        ax.set_xlabel("SNR per RE before beamforming gain (dB)")
        ax.grid(True, which="both", alpha=0.3)
    axes[0].set_ylabel("BLER (LDPC r=1/2, 16-QAM)")
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "link_bler.png", dpi=170)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-ues", type=int, default=1000)
    parser.add_argument("--test-sets", nargs="+", default=["uma_test", "uma_30kmh"])
    args = parser.parse_args()
    torch.set_num_threads(2)
    evaluate(test_sets=tuple(args.test_sets), num_ues=args.num_ues)


if __name__ == "__main__":
    main()
