import math

import numpy as np
import torch

from csi_fb.codebook import PARAM_COMBINATIONS, dft_beams, etype2, type1
from csi_fb.metrics import dominant_eigenvectors, sgcs


def _random_channel(n=64, seed=0):
    g = torch.Generator().manual_seed(seed)
    re = torch.randn(n, 12, 2, 32, generator=g)
    im = torch.randn(n, 12, 2, 32, generator=g)
    return torch.complex(re, im)


def test_orthogonal_groups_are_unitary():
    beams = dft_beams()
    for q1 in range(4):
        for q2 in range(4):
            g = beams[q1::4, q2::4].reshape(16, 16)
            assert torch.allclose(g @ g.conj().T, torch.eye(16, dtype=g.dtype), atol=1e-5)


def test_sgcs_is_phase_invariant_and_bounded():
    v = dominant_eigenvectors(_random_channel())
    assert torch.allclose(sgcs(v, v * torch.exp(torch.tensor(1.3j))), torch.ones(v.shape[:-1]), atol=1e-5)
    s = sgcs(v, torch.roll(v, 1, dims=-1))
    assert (s >= 0).all() and (s <= 1 + 1e-6).all()


def test_eigenvector_reference_port_is_real_positive():
    v = dominant_eigenvectors(_random_channel())
    ref = v.abs().pow(2).sum(-2).argmax(-1)
    vals = v[torch.arange(v.shape[0]), :, ref]
    assert torch.allclose(vals.imag, torch.zeros_like(vals.imag), atol=1e-5)
    assert (vals.real > 0).all()


def test_etype2_without_compression_or_quantization_is_exact():
    v = dominant_eigenvectors(_random_channel())
    v_hat, _ = etype2(v, 16, 1.0, 1.0, quantize=False)
    assert sgcs(v, v_hat).mean() > 0.9999


def test_bits_increase_with_parameter_combination_size():
    v = dominant_eigenvectors(_random_channel(8))
    bits = [etype2(v, *c)[1] for c in PARAM_COMBINATIONS]
    assert bits[0] == min(bits)
    assert type1(v)[1] == 8 + 2 * 12


def test_group_transform_is_unitary_and_payload_counts_side_info():
    from csi_fb.autoencoder import CSIAutoencoder, best_group, group_transform

    v = dominant_eigenvectors(_random_channel(16))
    g = best_group(v)
    w = group_transform(v, g)
    assert torch.allclose(w.abs().pow(2).sum(-1), v.abs().pow(2).sum(-1), atol=1e-5)
    assert torch.allclose(group_transform(w, g, inverse=True), v, atol=1e-5)
    assert CSIAutoencoder(46, 2, group_rotation=True).payload_bits == 96
    assert CSIAutoencoder(48, 2).payload_bits == 96


def test_predictor_starts_at_hold_and_ar_is_exact_on_a_sinusoid():
    from csi_fb.predictor import CSIPredictor, ar_per_ue, hold

    past = _random_channel(8).reshape(8, 1, 12, 2, 32).expand(8, 4, 12, 2, 32).clone()
    assert torch.allclose(CSIPredictor()(past), hold(past), atol=1e-5)
    # a single rotating phasor per entry is predicted exactly by AR(2)
    t = torch.arange(5, dtype=torch.float32)
    rot = torch.exp(1j * 0.7 * t).to(torch.complex64)
    base = _random_channel(4)  # [4, 12, 2, 32]
    seq = base[:, None] * rot[None, :, None, None, None]
    pred = ar_per_ue(seq[:, :4], ridge=0.0)
    assert torch.allclose(pred, seq[:, 4], atol=1e-3)


def test_link_level_helpers():
    import numpy as np

    from csi_fb.linklevel import CodedLink, mcnemar_p, required_snr_db, wilson

    link = CodedLink()
    gen = torch.Generator().manual_seed(0)
    # huge beamforming gain -> no errors; tiny gain -> every block fails
    assert not link.block_errors(torch.full((20, 12), 1e4), -10.0, gen).any()
    assert link.block_errors(torch.full((20, 12), 1e-4), -10.0, gen).all()
    assert abs(required_snr_db([0.0, 2.0], [1.0, 0.01]) - 1.0) < 1e-9
    a = np.array([True] * 30 + [False] * 70)
    assert mcnemar_p(a, a) == 1.0
    assert mcnemar_p(a, np.zeros(100, dtype=bool)) < 1e-6
    lo, hi = wilson(0, 1000)
    assert lo == 0.0 and 0 < hi < 0.005
