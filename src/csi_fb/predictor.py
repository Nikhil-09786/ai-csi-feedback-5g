"""UE-side CSI prediction: from the last 4 CSI-RS measurements (5 ms apart),
predict the channel at the next report instant (+5 ms).

Measurements are noisy (``snr_db``); the target is the noise-free channel.
Every method sees the same noisy history:

* ``hold``: reuse the latest measurement (no prediction; today's behaviour).
* ``ar_global``: one fixed linear predictor with 4 taps, fitted by least
  squares on the training set (a Wiener-style predictor).
* ``ar_per_ue``: a 2-tap linear (AR(2)) predictor fitted by least squares on
  each UE's own 4-sample history, using all antenna/subband entries. It adapts
  to that UE's Doppler and is a strong classical baseline.
* ``CSIPredictor``: a small neural network, described below.

The network works in the beam (angular) domain, where each of the 2 x 32
receive-antenna/beam pairs ("groups") is dominated by a few paths. A shared
MLP encodes each group's history across all 12 subbands. A pooled context
vector shares information between groups, such as the UE's Doppler. Each
group is normalized in scale and phase before the MLP and restored after it,
so the model learns the motion, not the absolute gain. It predicts a
correction to the latest measurement.
"""

from __future__ import annotations

import math

import torch
from torch import nn

from .autoencoder import _port_dft

HISTORY = 4


def make_windows(
    h: torch.Tensor, snr_db: float, generator: torch.Generator | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Slide over report instants: noisy past ``[N, 4, sb, rx, port]``, clean
    target ``[N, sb, rx, port]``. Unit average power per entry is assumed."""
    past, target = [], []
    for start in range(h.shape[1] - HISTORY):
        past.append(h[:, start : start + HISTORY])
        target.append(h[:, start + HISTORY])
    past = torch.cat(past)
    target = torch.cat(target)
    noise_std = math.sqrt(10 ** (-snr_db / 10) / 2)
    noise = torch.complex(
        torch.randn(past.shape, generator=generator),
        torch.randn(past.shape, generator=generator),
    )
    return past + noise_std * noise, target


def hold(past: torch.Tensor) -> torch.Tensor:
    return past[:, -1]


def fit_ar_global(past: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """4 complex taps minimizing ||target - sum_k a_k past[k]||^2 over all
    entries. Tap order: oldest to newest."""
    x = past.movedim(1, -1).reshape(-1, HISTORY)
    y = target.reshape(-1, 1)
    # clone: the solution is a view into a buffer the size of the data
    return torch.linalg.lstsq(x, y).solution.flatten().clone()


def ar_global(past: torch.Tensor, taps: torch.Tensor) -> torch.Tensor:
    return torch.einsum("nt...,t->n...", past, taps)


def ar_per_ue(past: torch.Tensor, ridge: float = 1e-3) -> torch.Tensor:
    """AR(2) fitted on each UE's own history, then applied one step ahead."""
    n = past.shape[0]
    p = past.reshape(n, HISTORY, -1)  # [n, 4, entries]
    # equations: p[2] = a1 p[1] + a2 p[0];  p[3] = a1 p[2] + a2 p[1]
    x = torch.cat(
        [torch.stack([p[:, 1], p[:, 0]], -1), torch.stack([p[:, 2], p[:, 1]], -1)], 1
    )  # [n, 2*entries, 2]
    y = torch.cat([p[:, 2], p[:, 3]], 1)[..., None]
    xh = x.conj().transpose(1, 2)
    gram = xh @ x + ridge * x.shape[1] * torch.eye(2, dtype=x.dtype)
    a = torch.linalg.solve(gram, xh @ y)  # [n, 2, 1]
    pred = a[:, 0] * p[:, 3] + a[:, 1] * p[:, 2]
    return pred.reshape(past.shape[0], *past.shape[2:])


class CSIPredictor(nn.Module):
    def __init__(self, num_subbands: int = 12, width: int = 192, context: int = 64):
        super().__init__()
        n_in = 2 * HISTORY * num_subbands
        self.num_subbands = num_subbands
        self.encode = nn.Sequential(
            nn.Linear(n_in, width), nn.GELU(), nn.Linear(width, width), nn.GELU()
        )
        self.to_context = nn.Linear(width, context)
        self.decode = nn.Sequential(
            nn.Linear(width + context, width),
            nn.GELU(),
            nn.Linear(width, 2 * num_subbands),
        )
        nn.init.zeros_(self.decode[-1].weight)
        nn.init.zeros_(self.decode[-1].bias)  # start exactly at "hold"

    def forward(self, past: torch.Tensor) -> torch.Tensor:
        """``past``: ``[N, 4, sb, rx, port]`` -> prediction ``[N, sb, rx, port]``."""
        f = _port_dft(past.device)
        x = past @ f  # beam domain
        n, t, s, r, b = x.shape
        g = x.permute(0, 3, 4, 1, 2)  # [N, rx, beam, time, sb]
        last = g[..., -1, :]  # [N, rx, beam, sb]
        scale = g.abs().pow(2).mean(dim=(-1, -2), keepdim=True).sqrt().clamp_min(1e-6)
        ref = last.sum(-1, keepdim=True)[..., None]  # [N, rx, beam, 1, 1]
        rot = ref.conj() / ref.abs().clamp_min(1e-9)
        gn = g * rot / scale
        feats = torch.cat([gn.real, gn.imag], -1).reshape(n, r * b, -1)
        e = self.encode(feats)  # [N, groups, width]
        ctx = self.to_context(e).mean(dim=1, keepdim=True).expand(-1, e.shape[1], -1)
        delta = self.decode(torch.cat([e, ctx], -1)).reshape(n, r, b, 2, s)
        delta = torch.complex(delta[..., 0, :], delta[..., 1, :])
        pred_g = (gn[..., -1, :] + delta) * scale[..., 0] / rot[..., 0]
        pred = pred_g.permute(0, 3, 1, 2)  # [N, sb, rx, beam]
        return pred @ f.conj().T
