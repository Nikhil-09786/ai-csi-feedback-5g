"""Conventional (non-AI) CSI feedback baselines.

Two codebooks in the style of TS 38.214, simplified for a fair, transparent
comparison (they are not bit-exact implementations of the specification):

* ``type1``: Type-I single-panel, rank 1. One wideband oversampled 2-D DFT
  beam (8 bits for N1 = N2 = 4, O1 = O2 = 4) and a QPSK co-phase between the
  two polarizations per subband (2 bits each).
* ``etype2``: Rel-16 enhanced Type-II, rank 1. L orthogonal DFT beams per
  polarization; the 2L x N3 subband coefficients are compressed with a DFT
  over subbands, keeping M taps; at most K0 = ceil(beta * 2LM) non-zero
  coefficients are reported with 3-bit differential amplitude and 16-PSK
  phase, plus a 4-bit reference amplitude for the weaker polarization.
  ``PARAM_COMBINATIONS`` follows the rank-1 paramCombination values
  (L, p_v, beta) used for 32 ports.

Both functions return the reconstructed precoders and the feedback size in
bits, so they plot on the same SGCS-versus-overhead axes as the AI model.
"""

from __future__ import annotations

import math

import torch

N1 = 4  # horizontal ports per polarization
N2 = 4  # vertical ports per polarization
O1 = 4
O2 = 4

# (L, p_v, beta)
PARAM_COMBINATIONS = (
    (2, 0.25, 0.25),
    (2, 0.25, 0.5),
    (4, 0.25, 0.25),
    (4, 0.25, 0.5),
    (4, 0.25, 0.75),
    (4, 0.5, 0.5),
    (6, 0.25, 0.5),
    (6, 0.25, 0.75),
)


def dft_beams(device="cpu") -> torch.Tensor:
    """All oversampled beams, ``[O1*N1, O2*N2, N2*N1 ports]``, unit norm.

    Port index within one polarization is ``row * N1 + col`` (row-major),
    matching ``dataset.port_permutation``.
    """
    rows = torch.arange(N2, device=device)
    cols = torch.arange(N1, device=device)
    m1 = torch.arange(O1 * N1, device=device)
    m2 = torch.arange(O2 * N2, device=device)
    phase = (
        cols[None, None, None, :] * m1[:, None, None, None] / (O1 * N1)
        + rows[None, None, :, None] * m2[None, :, None, None] / (O2 * N2)
    )
    b = torch.exp(2j * math.pi * phase.to(torch.float32)) / math.sqrt(N1 * N2)
    return b.reshape(O1 * N1, O2 * N2, N1 * N2).to(torch.complex64)


def _normalize(v: torch.Tensor) -> torch.Tensor:
    return v / v.abs().pow(2).sum(dim=-1, keepdim=True).sqrt().clamp_min(1e-12)


def type1(v: torch.Tensor) -> tuple[torch.Tensor, int]:
    """Type-I rank-1. ``v``: ``[batch, subband, 32]``."""
    beams = dft_beams(v.device).reshape(-1, N1 * N2)  # [256, 16]
    v1, v2 = v[..., :16], v[..., 16:]
    # Wideband beam: maximize power summed over subbands and polarizations.
    power = (v1 @ beams.conj().T).abs().pow(2).sum(1) + (
        v2 @ beams.conj().T
    ).abs().pow(2).sum(1)
    best = beams[power.argmax(dim=-1)]  # [batch, 16]
    a1 = (v1 * best[:, None].conj()).sum(-1)
    a2 = (v2 * best[:, None].conj()).sum(-1)
    qpsk = torch.tensor([1, 1j, -1, -1j], dtype=torch.complex64, device=v.device)
    cophase = (a2 * a1.conj())[..., None] * qpsk.conj()
    phi = qpsk[cophase.real.argmax(dim=-1)]  # [batch, subband]
    v_hat = torch.cat([best[:, None].expand_as(v1), phi[..., None] * best[:, None]], -1)
    bits = int(math.log2(beams.shape[0])) + 2 * v.shape[1]
    return _normalize(v_hat), bits


def _quantize_amplitude(x: torch.Tensor, levels: torch.Tensor) -> torch.Tensor:
    """Nearest level in the log domain."""
    lx = torch.log2(x.clamp_min(1e-12))[..., None]
    idx = (lx - torch.log2(levels)).abs().argmin(dim=-1)
    return levels[idx]


def etype2(
    v: torch.Tensor,
    num_beams: int,
    p_v: float,
    beta: float,
    quantize: bool = True,
) -> tuple[torch.Tensor, int]:
    """Rel-16 eType-II-style rank-1 feedback. ``v``: ``[batch, N3, 32]``.

    ``quantize=False`` skips amplitude/phase quantization (used in tests to
    check that the beam and tap projections are exact).
    """
    batch, n3, _ = v.shape
    device = v.device
    L = num_beams
    M = math.ceil(p_v * n3)
    k0 = math.ceil(beta * 2 * L * M)
    beams = dft_beams(device)  # [16, 16, 16]
    vp = v.reshape(batch, n3, 2, N1 * N2)  # [batch, N3, pol, 16]

    # 1) Orthogonal group (q1, q2) and its L strongest beams.
    best_energy = torch.full((batch,), -1.0, device=device)
    best_basis = torch.zeros(batch, L, N1 * N2, dtype=torch.complex64, device=device)
    for q1 in range(O1):
        for q2 in range(O2):
            group = beams[q1::O1, q2::O2].reshape(N1 * N2, N1 * N2)  # orthonormal
            energy = torch.einsum("bspn,kn->bspk", vp, group.conj()).abs().pow(2).sum((1, 2))
            top, idx = energy.topk(L, dim=-1)
            total = top.sum(-1)
            better = total > best_energy
            best_energy = torch.where(better, total, best_energy)
            best_basis[better] = group[idx[better]]

    # 2) Spatial coefficients per subband: [batch, 2L, N3]
    coeff = torch.einsum("bspn,bln->bpls", vp, best_basis.conj()).reshape(batch, 2 * L, n3)

    # 3) Frequency-domain compression: unitary DFT over subbands, keep M taps.
    dft = torch.fft.fft(torch.eye(n3, device=device), norm="ortho").to(torch.complex64)
    y = coeff @ dft  # [batch, 2L, N3 taps]
    tap_energy = y.abs().pow(2).sum(1)
    taps = tap_energy.topk(M, dim=-1).indices  # [batch, M]
    w2 = torch.gather(y, 2, taps[:, None, :].expand(batch, 2 * L, M))

    # 4) Keep the K0 strongest coefficients (bitmap), normalize by strongest.
    flat = w2.reshape(batch, -1)
    keep = flat.abs().topk(k0, dim=-1).indices
    mask = torch.zeros_like(flat.real, dtype=torch.bool).scatter_(1, keep, True)
    strongest = flat.abs().argmax(dim=-1)
    ref = torch.gather(flat, 1, strongest[:, None])
    flat = flat / ref  # strongest coefficient becomes exactly 1
    w = flat.reshape(batch, 2, L * M)

    # 5) Quantize: per-polarization reference amplitude (4 bits, strongest
    #    pol = 1), 3-bit differential amplitude, 16-PSK phase.
    ref_levels = torch.tensor([2 ** (-k / 4) for k in range(16)], device=device)
    diff_levels = torch.tensor([2 ** (-k / 2) for k in range(8)], device=device)
    m = mask.reshape(batch, 2, L * M)
    pol_ref = (w.abs() * m).amax(dim=-1)  # [batch, 2]; one of them is 1
    pol_ref_q = _quantize_amplitude(pol_ref, ref_levels)
    diff = w.abs() / pol_ref[..., None].clamp_min(1e-12)
    amp_q = pol_ref_q[..., None] * _quantize_amplitude(diff, diff_levels)
    phase_q = torch.round(torch.angle(w) / (2 * math.pi / 16)) * (2 * math.pi / 16)
    w_q = torch.polar(amp_q, phase_q) * m if quantize else w * m
    w_q = w_q.reshape(batch, 2 * L, M)

    # 6) Reconstruct per-subband precoders.
    y_hat = torch.zeros(batch, 2 * L, n3, dtype=torch.complex64, device=device)
    y_hat.scatter_(2, taps[:, None, :].expand(batch, 2 * L, M), w_q)
    coeff_hat = (y_hat @ dft.conj().T).reshape(batch, 2, L, n3)
    v_hat = torch.einsum("bpls,bln->bspn", coeff_hat, best_basis).reshape(batch, n3, -1)

    bits = (
        int(math.log2(O1 * O2))
        + math.ceil(math.log2(math.comb(N1 * N2, L)))
        + math.ceil(math.log2(math.comb(n3, M)))
        + 2 * L * M  # bitmap of non-zero coefficients
        + math.ceil(math.log2(k0))  # strongest-coefficient indicator
        + 4  # reference amplitude of the weaker polarization
        + 7 * (k0 - 1)  # 3-bit amplitude + 4-bit phase per remaining coefficient
    )
    return _normalize(v_hat), bits
