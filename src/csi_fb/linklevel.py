"""Coded link-level evaluation of CSI feedback pipelines.

SGCS says how close a precoder is to the ideal one. This module answers the
question an operator cares about: what BLER and throughput does that precoder
give when the gNB transmits?

For every test UE, every pipeline (e.g. "hold + eType-II") produces a rank-1
precoder ``w`` per subband from the UE's past measurements. The gNB then
transmits one LDPC-coded 16-QAM codeword (5G NR LDPC, rate 1/2, 1,536 coded
bits = 384 symbols, 32 per subband) through the **true channel at the time of
transmission** ``H``. The UE has two antennas and combines them with MRC,
assuming it knows its effective channel ``g = H w`` from DMRS. After MRC each
symbol sees an AWGN channel with SNR ``||H w||^2 / N0``, so it is simulated
exactly in that form, then soft-demapped (APP) and LDPC-decoded.

``snr_db`` is the per-resource-element SNR **before** beamforming gain
(channel entries have unit average power), so a good precoder shows up as a
lower SNR needed for the same BLER.

Every pipeline sees the same codewords and the same noise at each SNR, so
the comparison between pipelines is paired.
"""

from __future__ import annotations

import math

import numpy as np
import torch
from sionna.phy.fec.ldpc import LDPC5GDecoder, LDPC5GEncoder
from sionna.phy.mapping import Demapper, Mapper

K_INFO = 768
N_CODED = 1536
BITS_PER_SYMBOL = 4  # 16-QAM


class CodedLink:
    def __init__(self, num_subbands: int = 12, device: str = "cpu") -> None:
        self.num_subbands = num_subbands
        self.encoder = LDPC5GEncoder(K_INFO, N_CODED, device=device)
        self.decoder = LDPC5GDecoder(self.encoder, hard_out=True, num_iter=20, device=device)
        self.mapper = Mapper("qam", BITS_PER_SYMBOL, device=device)
        self.demapper = Demapper("app", "qam", BITS_PER_SYMBOL, device=device)
        n_sym = N_CODED // BITS_PER_SYMBOL
        if n_sym % num_subbands:
            raise ValueError("symbols must split evenly over subbands")
        self.symbols_per_subband = n_sym // num_subbands

    def block_errors(
        self,
        gain: torch.Tensor,
        snr_db: float,
        generator: torch.Generator,
    ) -> torch.Tensor:
        """``gain``: ``[batch, subband]`` = ||H w||^2. Returns bool block errors.

        The generator is consumed identically for every pipeline at a given
        SNR, so all pipelines share bits and noise realizations.
        """
        batch = gain.shape[0]
        bits = torch.randint(0, 2, (batch, K_INFO), generator=generator).float()
        x = self.mapper(self.encoder(bits))  # [batch, 384]
        noise = torch.complex(
            torch.randn(x.shape, generator=generator),
            torch.randn(x.shape, generator=generator),
        ) / math.sqrt(2.0)
        n0 = 10 ** (-snr_db / 10)
        g = gain.repeat_interleave(self.symbols_per_subband, dim=1).to(torch.float32)
        # after MRC: x_hat = x + noise * sqrt(n0 / g),  effective N0 = n0 / g
        no_eff = n0 / g.clamp_min(1e-12)
        x_hat = x + noise * no_eff.sqrt()
        llr = self.demapper(x_hat, no_eff)
        bits_hat = self.decoder(llr)
        return (bits_hat != bits).any(dim=-1)


def beamforming_gain(h: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """||H w||^2 per subband. ``h``: [N, sb, rx, port]; ``w``: [N, sb, port]."""
    return torch.einsum("nsrp,nsp->nsr", h, w).abs().pow(2).sum(-1)


def required_snr_db(snrs: list[float], bler: list[float], target: float = 0.1) -> float:
    """SNR where BLER crosses ``target`` (log-BLER linear interpolation)."""
    for (s0, b0), (s1, b1) in zip(zip(snrs, bler), zip(snrs[1:], bler[1:])):
        if b0 >= target >= b1 and b0 > b1:
            l0, l1, lt = (math.log10(max(b, 1e-6)) for b in (b0, b1, target))
            return s0 + (s1 - s0) * (l0 - lt) / (l0 - l1)
    return float("nan")


def wilson(errors: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p = errors / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def mcnemar_p(a_err: np.ndarray, b_err: np.ndarray) -> float:
    """Exact two-sided McNemar test on paired block outcomes."""
    b = int(np.sum(a_err & ~b_err))
    c = int(np.sum(~a_err & b_err))
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * tail)
