"""Evaluate CSI compression, prediction, and the two combined.

Writes CSVs, figures and run metadata under ``results/``.

1. Compression: SGCS vs. feedback bits for Type-I, eType-II-style and the AI
   autoencoders, on UMa (training scenario) and UMi (unseen scenario), using
   report 0 of each test sequence.
2. Prediction: SGCS of the predicted next-report precoder for hold,
   global AR, per-UE AR(2) and the AI predictor, per test set and speed.
3. End-to-end: the precoder the gNB reconstructs vs. the true precoder at
   the time it is applied (one report period later), for today's pipeline
   (hold + eType-II) and the AI pipeline (prediction + autoencoder).

Intervals are 95% normal-approximation intervals over test sequences
(1.96 * standard error of the per-sample SGCS).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import platform
import statistics
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import sionna
import torch

from .autoencoder import CSIAutoencoder
from .codebook import PARAM_COMBINATIONS, etype2, type1
from .metrics import dominant_eigenvectors, sgcs
from .predictor import CSIPredictor, ar_global, ar_per_ue, hold, make_windows


def _summ(per_sample: torch.Tensor) -> dict[str, float]:
    x = per_sample.double()
    half = 1.96 * x.std().item() / math.sqrt(x.numel())
    m = x.mean().item()
    return {"sgcs": m, "ci95_low": m - half, "ci95_high": m + half, "n": x.numel()}


def _write(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def _load(name: str, data_dir: Path) -> torch.Tensor:
    return torch.from_numpy(np.load(data_dir / f"{name}.npy"))


def _latency_ms(fn, repeats: int = 50) -> float:
    with torch.inference_mode():
        for _ in range(5):
            fn()
        t = []
        for _ in range(repeats):
            s = time.perf_counter()
            fn()
            t.append((time.perf_counter() - s) * 1000)
    return statistics.median(t)


AE_LABELS = {
    (False, False): "AI autoencoder (v1)",
    (True, False): "AI autoencoder (v2, beam-group front end)",
    (True, True): "AI autoencoder (v2, trained on UMa+UMi)",
}


def ae_label(m: CSIAutoencoder) -> str:
    return AE_LABELS[(m.group_rotation, m.mixed)]


def load_autoencoders(art: Path) -> list[CSIAutoencoder]:
    models = []
    for p in art.glob("ae*_*bits.pt"):
        ck = torch.load(p, weights_only=False)
        m = CSIAutoencoder(
            ck["latent_dim"],
            ck["bits_per_value"],
            width=ck.get("width", 512),
            group_rotation=ck.get("group_rotation", False),
        )
        m.load_state_dict(ck["state_dict"])
        m.mixed = "umi_train_extra_precoders.npy" in ck.get("training_files", [])
        models.append(m.eval())
    return sorted(models, key=lambda m: (m.group_rotation, m.mixed, m.payload_bits))


def evaluate(data_dir="data", art_dir="artifacts", out_dir="results", seed=99) -> None:
    torch.manual_seed(seed)
    data_dir, art, out = Path(data_dir), Path(art_dir), Path(out_dir)
    aes = load_autoencoders(art)
    pck = torch.load(art / "predictor.pt", weights_only=False)
    predictor = CSIPredictor()
    predictor.load_state_dict(pck["state_dict"])
    predictor.eval()
    taps = pck["ar_global_taps"]
    snr_db = pck["snr_db"]
    gen = torch.Generator().manual_seed(seed)

    # ---- 1. compression -------------------------------------------------
    comp_rows = []
    for split in ("uma_test", "umi_test", "rma_test"):
        v = dominant_eigenvectors(_load(split, data_dir)[:, 0])
        with torch.inference_mode():
            vh, bits = type1(v)
            comp_rows.append({"test_set": split, "method": "Type-I", "config": "rank 1",
                              "bits": bits, **_summ(sgcs(v, vh).mean(-1))})
            for L, pv, beta in PARAM_COMBINATIONS:
                vh, bits = etype2(v, L, pv, beta)
                comp_rows.append({"test_set": split, "method": "eType-II-style",
                                  "config": f"L={L}, pv={pv}, beta={beta}", "bits": bits,
                                  **_summ(sgcs(v, vh).mean(-1))})
            for m in aes:
                comp_rows.append({"test_set": split, "method": ae_label(m),
                                  "config": f"{m.latent_dim} x {m.bits_per_value} bits"
                                  + (" + 4-bit group" if m.group_rotation else ""),
                                  "bits": m.payload_bits, **_summ(sgcs(v, m(v)).mean(-1))})
        print(f"compression done: {split}", flush=True)
    _write(comp_rows, out / "compression.csv")

    # ---- 2. prediction --------------------------------------------------
    pred_rows = []
    pred_cache = {}
    seed_models = {}
    for p in sorted(art.glob("predictor*.pt")):
        ck = torch.load(p, weights_only=False)
        m = CSIPredictor()
        m.load_state_dict(ck["state_dict"])
        seed_models[ck["seed"]] = m.eval()
    seed_rows = []
    pred_splits = ("uma_test", "umi_test", "rma_test", "uma_30kmh", "uma_60kmh", "uma_90kmh")
    for split in pred_splits:
        past, target = make_windows(_load(split, data_dir), snr_db, gen)
        vt = dominant_eigenvectors(target)
        with torch.inference_mode():
            preds = {
                "Hold (last report)": hold(past),
                "AR, fixed 4-tap": ar_global(past, taps),
                "AR(2), per-UE fit": ar_per_ue(past),
                "AI predictor": predictor(past),
            }
        for name, hp in preds.items():
            err = (hp - target).abs().pow(2).sum((-1, -2, -3))
            nmse = (err / target.abs().pow(2).sum((-1, -2, -3))).mean().item()
            pred_rows.append({"test_set": split, "method": name,
                              "nmse_db": 10 * math.log10(nmse),
                              **_summ(sgcs(vt, dominant_eigenvectors(hp)).mean(-1))})
        with torch.inference_mode():
            for s_, m_ in seed_models.items():
                seed_rows.append({"test_set": split, "seed": s_,
                                  **_summ(sgcs(vt, dominant_eigenvectors(m_(past))).mean(-1))})
        pred_cache[split] = (past, target, preds)
        print(f"prediction done: {split}", flush=True)
    _write(pred_rows, out / "prediction.csv")
    _write(seed_rows, out / "prediction_seeds.csv")

    # ---- 3. end-to-end: what the gNB has when it applies the precoder ----
    e2e_rows = []
    # best available model at ~192 bits (v2 if trained)
    ae_ref = max(
        (m for m in aes if abs(m.payload_bits - 192) <= 4 and not m.mixed),
        key=lambda m: m.group_rotation,
    )
    et_cfg = (4, 0.5, 0.5)  # largest pv; ~240 bits
    for split in ("uma_30kmh", "uma_60kmh", "uma_test"):
        past, target, preds = pred_cache[split]
        vt = dominant_eigenvectors(target)
        v_hold = dominant_eigenvectors(preds["Hold (last report)"])
        v_ai = dominant_eigenvectors(preds["AI predictor"])
        with torch.inference_mode():
            today, et_bits = etype2(v_hold, *et_cfg)
            combos = {
                f"Hold + eType-II ({et_bits} bits)": today,
                f"Hold + AI autoencoder ({ae_ref.payload_bits} bits)": ae_ref(v_hold),
                f"AI predictor + eType-II ({et_bits} bits)": etype2(v_ai, *et_cfg)[0],
                f"AI predictor + AI autoencoder ({ae_ref.payload_bits} bits)": ae_ref(v_ai),
            }
        for name, vh in combos.items():
            e2e_rows.append({"test_set": split, "pipeline": name,
                             **_summ(sgcs(vt, vh).mean(-1))})
    _write(e2e_rows, out / "end_to_end.csv")

    # ---- complexity -------------------------------------------------------
    v1 = dominant_eigenvectors(_load("uma_test", data_dir)[:1, 0])
    p1 = pred_cache["uma_test"][0][:1]
    complexity = {
        "autoencoders": [
            {
                "model": ae_label(m),
                "bits": m.payload_bits,
                "encoder_params": sum(p.numel() for p in m.encoder.parameters()),
                "decoder_params": sum(p.numel() for p in m.decoder.parameters()),
                "encode_latency_ms_p50": _latency_ms(lambda m=m: m.encode(v1)),
            }
            for m in aes
        ],
        "predictor_params": sum(p.numel() for p in predictor.parameters()),
        "predictor_latency_ms_p50": _latency_ms(lambda: predictor(p1)),
        "etype2_latency_ms_p50": _latency_ms(lambda: etype2(v1, *et_cfg)),
        "note": "single report, CPU, batch 1, PyTorch eager; indicative only",
    }
    meta = {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "sionna": sionna.__version__,
        "platform": platform.platform(),
        "seed": seed,
        "csi_rs_snr_db_for_prediction": snr_db,
        "dataset": json.loads((data_dir / "metadata.json").read_text()),
        "complexity": complexity,
    }
    (out / "run_metadata.json").write_text(json.dumps(meta, indent=2))
    plot(comp_rows, pred_rows, out / "figures")
    print("wrote", out.resolve())


def plot(comp_rows, pred_rows, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    splits = [s for s in ("uma_test", "umi_test", "rma_test")
              if any(r["test_set"] == s for r in comp_rows)]
    fig, axes = plt.subplots(1, len(splits), figsize=(5.4 * len(splits), 4.4), sharey=True)
    titles = {"uma_test": "UMa", "umi_test": "UMi", "rma_test": "RMa (unseen by all models)"}
    styles = {"Type-I": ("s", "tab:gray"), "eType-II-style": ("o", "tab:blue"),
              AE_LABELS[(False, False)]: ("^", "tab:orange"),
              AE_LABELS[(True, False)]: ("D", "tab:red"),
              AE_LABELS[(True, True)]: ("P", "tab:purple")}
    for ax, split in zip(axes, splits):
        for method, (mk, col) in styles.items():
            rows = sorted((r for r in comp_rows if r["test_set"] == split
                           and r["method"] == method), key=lambda r: r["bits"])
            if not rows:
                continue
            # codebook parameter combinations are separate points, not a curve
            ax.plot([r["bits"] for r in rows], [r["sgcs"] for r in rows],
                    marker=mk, color=col,
                    linestyle="-" if method.startswith("AI") else "none",
                    label=method)
        ax.set_title(titles[split])
        ax.set_xlabel("Feedback payload (bits per report)")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Mean SGCS (rank 1)")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "sgcs_vs_bits.png", dpi=170)
    plt.close(fig)

    order = ["uma_30kmh", "uma_60kmh", "uma_90kmh", "umi_test", "rma_test"]
    labels = ["UMa 30 km/h", "UMa 60 km/h", "UMa 90 km/h\n(beyond training)",
              "UMi 0-60 km/h\n(unseen scenario)", "RMa 0-60 km/h\n(unseen scenario)"]
    methods = ["Hold (last report)", "AR, fixed 4-tap", "AR(2), per-UE fit", "AI predictor"]
    colors = ["tab:gray", "tab:olive", "tab:blue", "tab:red"]
    fig, ax = plt.subplots(figsize=(10.5, 4.4))
    w = 0.2
    for i, (m, c) in enumerate(zip(methods, colors)):
        rows = {r["test_set"]: r for r in pred_rows if r["method"] == m}
        x = np.arange(len(order)) + (i - 1.5) * w
        y = [rows[s]["sgcs"] for s in order]
        err = [rows[s]["sgcs"] - rows[s]["ci95_low"] for s in order]
        ax.bar(x, y, w, yerr=err, color=c, label=m, capsize=2)
    ax.set_xticks(np.arange(len(order)), labels)
    ax.set_ylabel("SGCS of predicted precoder (+5 ms)")
    ax.set_ylim(0, 1)
    ax.set_title("CSI prediction one report period ahead (CSI-RS SNR 20 dB)")
    ax.legend(fontsize=8, ncol=2)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "prediction_by_speed.png", dpi=170)
    plt.close(fig)


def replot(out: Path = Path("results")) -> None:
    """Redraw figures from the saved CSVs without re-running the evaluation."""
    def read(name):
        with (out / name).open() as f:
            rows = list(csv.DictReader(f))
        for r in rows:
            for k in ("bits", "sgcs", "ci95_low", "ci95_high"):
                if k in r:
                    r[k] = float(r[k])
        return rows
    plot(read("compression.csv"), read("prediction.csv"), out / "figures")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replot", action="store_true")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--artifacts", default="artifacts")
    parser.add_argument("--out", default="results")
    args = parser.parse_args()
    if args.replot:
        replot(Path(args.out))
        return
    torch.set_num_threads(2)
    evaluate(args.data_dir, args.artifacts, args.out)


if __name__ == "__main__":
    main()
