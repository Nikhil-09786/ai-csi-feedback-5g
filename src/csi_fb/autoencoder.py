"""Two-sided AI CSI compression model (UE encoder, gNB decoder).

Input: rank-1 precoders for every subband, ``[batch, 12, 32]`` complex.
They are first moved to the angular-delay domain with a fixed unitary
transform: a 2-D DFT over each polarization's 4 x 4 ports, then a DFT over
the 12 subbands. Channel energy is concentrated in a few beam/delay bins
there, which makes the vector easier to compress; the transform is exactly
invertible.

The encoder outputs ``latent_dim`` values in (0, 1); each is uniformly
quantized to ``bits_per_value`` bits, so the feedback payload is exactly
``latent_dim * bits_per_value`` bits. Rounding has no gradient, so training
uses the straight-through estimator. The decoder maps the bits back to
precoders, and training maximizes SGCS directly.
"""

from __future__ import annotations

import math

import torch
from torch import nn

from .codebook import dft_beams
from .metrics import to_complex, to_real


def _port_dft(device) -> torch.Tensor:
    """Unitary 32 x 32 transform: 2-D DFT per polarization (block diagonal)."""
    f4 = torch.fft.fft(torch.eye(4, device=device), norm="ortho")
    f16 = torch.kron(f4, f4)
    f = torch.zeros(32, 32, dtype=torch.complex64, device=device)
    f[:16, :16] = f16
    f[16:, 16:] = f16
    return f


def to_angular_delay(v: torch.Tensor) -> torch.Tensor:
    """``[batch, subband, port]`` -> same shape, angular-delay domain."""
    x = v @ _port_dft(v.device)
    return torch.fft.fft(x, dim=-2, norm="ortho")


def from_angular_delay(x: torch.Tensor) -> torch.Tensor:
    v = torch.fft.ifft(x, dim=-2, norm="ortho")
    return v @ _port_dft(x.device).conj().T


def _group_bases(device) -> torch.Tensor:
    """The 16 orthogonal DFT beam groups, ``[16, 16 beams, 16 ports]``."""
    b = dft_beams(device)
    return torch.stack(
        [b[q1::4, q2::4].reshape(16, 16) for q1 in range(4) for q2 in range(4)]
    )


def best_group(v: torch.Tensor) -> torch.Tensor:
    """Index (0..15) of the orthogonal beam group where ``v`` is most
    concentrated (largest sum of |c|^4). Costs 4 bits of side information,
    the same group selection eType-II reports."""
    g = _group_bases(v.device)  # [16, 16, 16]
    vp = v.reshape(*v.shape[:-1], 2, 16)  # [batch, sb, pol, 16]
    c = torch.einsum("bspn,gkn->bgspk", vp, g.conj())
    return c.abs().pow(4).sum(dim=(2, 3, 4)).argmax(dim=-1)


def group_transform(v: torch.Tensor, group: torch.Tensor, inverse: bool = False):
    """Unitary per-polarization beam transform using each sample's group."""
    g = _group_bases(v.device)[group]  # [batch, 16, 16]
    vp = v.reshape(*v.shape[:-1], 2, 16)
    if inverse:
        out = torch.einsum("bspk,bkn->bspn", vp, g)
    else:
        out = torch.einsum("bspn,bkn->bspk", vp, g.conj())
    return out.reshape(v.shape)


class UniformQuantizer(nn.Module):
    def __init__(self, bits: int) -> None:
        super().__init__()
        self.levels = 2**bits - 1

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        q = torch.round(z * self.levels) / self.levels
        return z + (q - z).detach()  # straight-through estimator


def _mlp(sizes: list[int]) -> nn.Sequential:
    layers: list[nn.Module] = []
    for i, (a, b) in enumerate(zip(sizes[:-1], sizes[1:])):
        layers.append(nn.Linear(a, b))
        if i < len(sizes) - 2:
            layers += [nn.LayerNorm(b), nn.GELU()]
    return nn.Sequential(*layers)


class CSIAutoencoder(nn.Module):
    def __init__(
        self,
        latent_dim: int,
        bits_per_value: int = 2,
        num_subbands: int = 12,
        num_ports: int = 32,
        width: int = 512,
        group_rotation: bool = False,
    ) -> None:
        super().__init__()
        self.group_rotation = group_rotation
        self.latent_dim = latent_dim
        self.bits_per_value = bits_per_value
        self.num_subbands = num_subbands
        self.num_ports = num_ports
        n = 2 * num_subbands * num_ports
        self.encoder = _mlp([n, width, width // 2, latent_dim])
        self.quantizer = UniformQuantizer(bits_per_value)
        extra = 16 if group_rotation else 0  # one-hot group at the decoder
        self.decoder = _mlp([latent_dim + extra, width // 2, width, n])

    @property
    def payload_bits(self) -> int:
        side = 4 if self.group_rotation else 0
        return self.latent_dim * self.bits_per_value + side

    def _to_domain(self, v: torch.Tensor, group: torch.Tensor | None) -> torch.Tensor:
        if group is None:
            return to_angular_delay(v)
        return torch.fft.fft(group_transform(v, group), dim=-2, norm="ortho")

    def _from_domain(self, x: torch.Tensor, group: torch.Tensor | None) -> torch.Tensor:
        if group is None:
            return from_angular_delay(x)
        return group_transform(torch.fft.ifft(x, dim=-2, norm="ortho"), group, inverse=True)

    def encode(self, v: torch.Tensor, group: torch.Tensor | None = None) -> torch.Tensor:
        """UE side: precoders -> quantized values in [0, 1] (the report)."""
        x = self._to_domain(v, group)
        # scale so typical entries are O(1)
        x = to_real(x.reshape(x.shape[0], -1)) * math.sqrt(self.num_subbands)
        return self.quantizer(torch.sigmoid(self.encoder(x)))

    def decode(self, q: torch.Tensor, group: torch.Tensor | None = None) -> torch.Tensor:
        """gNB side: report -> unit-norm precoder per subband."""
        z = 2.0 * q - 1.0
        if group is not None:
            z = torch.cat([z, nn.functional.one_hot(group, 16).to(z.dtype)], -1)
        x = to_complex(self.decoder(z))
        x = x.reshape(q.shape[0], self.num_subbands, self.num_ports)
        v = self._from_domain(x, group)
        return v / v.abs().pow(2).sum(-1, keepdim=True).sqrt().clamp_min(1e-12)

    def forward(self, v: torch.Tensor) -> torch.Tensor:
        group = best_group(v) if self.group_rotation else None
        return self.decode(self.encode(v, group), group)
