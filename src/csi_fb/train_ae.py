"""Train CSI autoencoders for several feedback sizes on UMa training data."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from .autoencoder import CSIAutoencoder
from .metrics import dominant_eigenvectors, sgcs


def load_precoders(path: str | Path, all_reports: bool = True) -> torch.Tensor:
    """Precoders ``[N, 12, 32]``; every report instant, or only report 0."""
    h = torch.from_numpy(np.load(path))
    if not all_reports:
        h = h[:, :1]
    v = dominant_eigenvectors(h)  # [seq, report, subband, port]
    return v.reshape(-1, *v.shape[-2:])


def train(
    latent_dim: int,
    bits_per_value: int = 2,
    epochs: int = 15,
    batch_size: int = 256,
    learning_rate: float = 1e-3,
    data_dir: str | Path = "data",
    out_dir: str | Path = "artifacts",
    seed: int = 7,
    width: int = 512,
    group_rotation: bool = False,
    tag: str = "",
    extra_files: tuple[str, ...] = ("uma_train_extra_precoders.npy",),
) -> Path:
    torch.manual_seed(seed)
    v = load_precoders(Path(data_dir) / "uma_train.npy")
    # hold out the last 5% of sequences (all their reports) for validation
    n_val = int(0.05 * v.shape[0])
    v_train, v_val = v[:-n_val], v[-n_val:]
    for name in extra_files:
        extra = Path(data_dir) / name
        if extra.exists():
            v_train = torch.cat([v_train, torch.from_numpy(np.load(extra))])
    model = CSIAutoencoder(latent_dim, bits_per_value, width=width, group_rotation=group_rotation)
    opt = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    steps = epochs * (v_train.shape[0] // batch_size)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, learning_rate, total_steps=steps)
    print(
        f"bits={model.payload_bits} params={sum(p.numel() for p in model.parameters())} "
        f"train={v_train.shape[0]} val={v_val.shape[0]}",
        flush=True,
    )
    start = time.time()
    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(v_train.shape[0])
        for i in range(v_train.shape[0] // batch_size):
            batch = v_train[perm[i * batch_size : (i + 1) * batch_size]]
            loss = 1.0 - sgcs(batch, model(batch)).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
        if epoch % 5 == 4 or epoch == epochs - 1:
            model.eval()
            with torch.no_grad():
                val = sgcs(v_val, model(v_val)).mean().item()
            print(
                f"  epoch {epoch + 1}/{epochs} train_sgcs={1 - loss.item():.4f} "
                f"val_sgcs={val:.4f} ({time.time() - start:.0f} s)",
                flush=True,
            )
    out = Path(out_dir) / f"ae{tag}_{model.payload_bits}bits.pt"
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "latent_dim": latent_dim,
            "bits_per_value": bits_per_value,
            "width": width,
            "group_rotation": group_rotation,
            "training_files": ["uma_train.npy", *extra_files],
            "epochs": epochs,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "seed": seed,
            "val_sgcs": val,
        },
        out,
    )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--latent-dims", nargs="+", type=int, default=[24, 48, 96, 160])
    parser.add_argument("--bits-per-value", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--group-rotation", action="store_true")
    parser.add_argument("--tag", default="")
    parser.add_argument("--extra-files", nargs="*", default=["uma_train_extra_precoders.npy"])
    args = parser.parse_args()
    torch.set_num_threads(2)
    for d in args.latent_dims:
        train(d, args.bits_per_value, args.epochs, width=args.width,
              group_rotation=args.group_rotation, tag=args.tag,
              extra_files=tuple(args.extra_files))


if __name__ == "__main__":
    main()
