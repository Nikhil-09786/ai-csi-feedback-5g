"""Eigenvector extraction and the SGCS metric used in 3GPP AI-CSI studies."""

from __future__ import annotations

import torch


def dominant_eigenvectors(h: torch.Tensor) -> torch.Tensor:
    """Rank-1 precoder per subband: the dominant right singular vector of H.

    ``h``: ``[..., subband, ue_ant, port]`` complex. Returns ``[..., subband,
    port]`` unit-norm vectors, i.e. the dominant eigenvector of ``H^H H`` for
    each subband. Each vector's phase is fixed so that the reference port (the
    strongest port over all subbands) is real and positive. That makes
    neighbouring subbands vary smoothly, which the codebook and the AI model
    both rely on.
    """
    _, _, vh = torch.linalg.svd(h, full_matrices=False)
    v = vh[..., 0, :].conj()  # [..., subband, port]
    ref = v.abs().pow(2).sum(dim=-2).argmax(dim=-1)  # [...]
    ref_val = torch.gather(
        v, -1, ref[..., None, None].expand(*v.shape[:-1], 1)
    )  # [..., subband, 1]
    phase = ref_val / ref_val.abs().clamp_min(1e-12)
    return v * phase.conj()


def sgcs(v: torch.Tensor, v_hat: torch.Tensor) -> torch.Tensor:
    """Squared generalized cosine similarity |v^H v_hat|^2 / (|v|^2 |v_hat|^2).

    Computed per subband; 1 is a perfect direction, phase is ignored.
    Returns a tensor shaped like ``v`` without the last axis.
    """
    num = (v.conj() * v_hat).sum(dim=-1).abs().pow(2)
    den = v.abs().pow(2).sum(dim=-1) * v_hat.abs().pow(2).sum(dim=-1)
    return num / den.clamp_min(1e-12)


def to_real(v: torch.Tensor) -> torch.Tensor:
    """complex ``[..., n]`` -> real ``[..., 2n]`` (real parts, then imaginary)."""
    return torch.cat([v.real, v.imag], dim=-1)


def to_complex(x: torch.Tensor) -> torch.Tensor:
    n = x.shape[-1] // 2
    return torch.complex(x[..., :n], x[..., n:])
