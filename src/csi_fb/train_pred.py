"""Train the CSI predictor on UMa sequences with speeds of 0-60 km/h."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from .predictor import CSIPredictor, fit_ar_global, make_windows


def nmse(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    err = (pred - target).abs().pow(2).sum(dim=(-1, -2, -3))
    return err / target.abs().pow(2).sum(dim=(-1, -2, -3))


def train(
    epochs: int = 30,
    batch_size: int = 128,
    learning_rate: float = 2e-3,
    snr_db: float = 20.0,
    data_dir: str | Path = "data",
    out_dir: str | Path = "artifacts",
    seed: int = 11,
) -> Path:
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    h = torch.from_numpy(np.load(Path(data_dir) / "uma_train.npy"))
    n_val = int(0.05 * h.shape[0])
    past, target = make_windows(h[:-n_val], snr_db, gen)
    vpast, vtarget = make_windows(h[-n_val:], snr_db, gen)
    taps = fit_ar_global(past, target)

    model = CSIPredictor()
    opt = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    steps = epochs * (past.shape[0] // batch_size)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, learning_rate, total_steps=steps)
    print(
        f"params={sum(p.numel() for p in model.parameters())} windows={past.shape[0]}",
        flush=True,
    )
    start = time.time()
    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(past.shape[0])
        for i in range(past.shape[0] // batch_size):
            idx = perm[i * batch_size : (i + 1) * batch_size]
            loss = nmse(model(past[idx]), target[idx]).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
        if epoch % 5 == 4 or epoch == epochs - 1:
            model.eval()
            with torch.no_grad():
                val = nmse(model(vpast), vtarget).mean().item()
                hold = nmse(vpast[:, -1], vtarget).mean().item()
            print(
                f"  epoch {epoch + 1}/{epochs} val_nmse_db={10 * np.log10(val):.2f} "
                f"(hold {10 * np.log10(hold):.2f}) ({time.time() - start:.0f} s)",
                flush=True,
            )
    out = Path(out_dir) / ("predictor.pt" if seed == 11 else f"predictor_seed{seed}.pt")
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "ar_global_taps": taps,
            "snr_db": snr_db,
            "epochs": epochs,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "seed": seed,
        },
        out,
    )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--snr-db", type=float, default=20.0)
    parser.add_argument("--seed", type=int, default=11)
    args = parser.parse_args()
    torch.set_num_threads(2)
    train(args.epochs, snr_db=args.snr_db, seed=args.seed)


if __name__ == "__main__":
    main()
