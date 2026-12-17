# AI CSI Feedback for 5G NR: Compression and Prediction

Can AI improve the CSI a gNB has when it beamforms, and does that show up as **lower BLER**? This project measures it against 3GPP-style codebooks on 3GPP TR 38.901 channels. It reports the 3GPP intermediate KPI (SGCS) and **coded link-level BLER** (5G LDPC, 16-QAM), including where AI helps and where it doesn't.

It covers the two use cases studied in 3GPP Rel-18/19 "AI/ML for the NR air interface":

1. **CSI compression.** A two-sided autoencoder (encoder at the UE, decoder at the gNB) is compared with Type-I and Rel-16 eType-II-style codebooks.
2. **CSI prediction.** A UE-side neural predictor forecasts the channel at the next report (+5 ms) from the last four noisy measurements. It is compared with "hold the last report" and two linear predictors.

Both are then combined end-to-end. The resulting precoder is applied to the **true channel at transmission time**, and the decoded BLER is measured.

## Key results

| Question | Answer (measured) |
| --- | --- |
| Does AI prediction lower BLER? | **Yes.** At 30 km/h it needs **1.2 dB less SNR** for 10% BLER than today's pipeline, and 0.7 dB less than classical AR(2) prediction. |
| Does AI compression beat eType-II? | **With diverse training, yes, at ~190 bits.** Trained on UMa+UMi, the autoencoder beats eType-II at 189 bits on UMa, UMi and **RMa, which no model saw** (0.931 vs 0.908). It does not reach the codebook's 243-bit setting. |
| What limits performance most? | **CSI ageing, not feedback bits.** Today's pipeline needs ~4.4 dB more SNR than perfect CSI (UMa 0–60 km/h); with 5 ms-old CSI at 30 km/h, 32-bit Type-I even beats 243-bit eType-II. |
| Is the predictor result robust? | 3 training seeds differ by at most 0.002 SGCS on any test set. |

## Setup

| | |
| --- | --- |
| Channel model | Sionna 2.2.1, 3GPP TR 38.901, downlink, 3.5 GHz, outdoor UEs. **UMa** for training; **UMi** used only in mixed training; **RMa** never used for training |
| gNB array | 4 x 4 dual-polarized panel: 32 CSI-RS ports (N1 = N2 = 4) |
| UE | 2 antennas (one dual-polarized element) |
| Band | 48 PRBs at 30 kHz SCS, 12 subbands of 4 PRBs |
| CSI | Rank 1; precoder = dominant eigenvector per subband |
| Reports | 5 ms period; 6 consecutive reports per UE sequence |
| Speeds | Training 0–60 km/h; tests at 30, 60 and 90 km/h (beyond training) |
| Prediction input | Last 4 measurements at CSI-RS SNR 20 dB |
| Data | UMa training: 16k sequences + 96k extra users; UMi extra: 96k users; 2,000 test sequences per set. All seeds are separate from the test sets |

## 1. Coded link-level BLER

![Link BLER](results/figures/link_bler.png)

Each UE receives one LDPC codeword (rate 1/2, 1,536 coded bits, 16-QAM) spread over all 12 subbands. It is precoded with each pipeline's precoder and passed through the true channel 5 ms after the last measurement. The UE combines its 2 antennas with MRC, then APP demapping and 20 LDPC iterations. There are 1,000 UEs per test set. All pipelines share the same bits and noise, so comparisons are paired (McNemar test).

| Pipeline | Bits | SNR for 10% BLER, UMa 0–60 km/h | SNR for 10% BLER, UMa 30 km/h |
| --- | ---: | ---: | ---: |
| Perfect CSI (upper bound) | ∞ | −8.70 dB | −8.64 dB |
| Hold + Type-I | 32 | −4.55 dB | −3.94 dB |
| **Hold + eType-II (today)** | 243 | **−4.25 dB** | **−3.64 dB** |
| AR(2) prediction + eType-II | 243 | −4.69 dB | −4.21 dB |
| **AI prediction + eType-II** | 243 | **−4.89 dB** | **−4.88 dB** |
| Hold + AI autoencoder v2 | 192 | −4.55 dB | −3.92 dB |
| AI prediction + AI autoencoder v2 | 192 | −4.73 dB | −4.67 dB |

These SNR values are interpolated between simulated points 2 dB apart. Per-point BLER, Wilson intervals, goodput and McNemar p-values are in `results/link_bler.csv`.

- **At 30 km/h and −6 dB:** 215 of 1,000 blocks failed with AI prediction + eType-II, against 344 for today's pipeline (paired McNemar p ≈ 3.5 × 10⁻²⁴) and 274 for AR(2) prediction (Wilson intervals 19.1–24.2% vs 24.7–30.2%).
- **Ageing dominates.** Even the best realistic pipeline is ~3.8 dB from perfect CSI at 30 km/h. The mean beamforming-gain loss is only 2.0–2.7 dB (`results/link_summary.csv`). The BLER gap is larger because stale CSI sometimes leaves a subband in a deep fade, and one bad subband is enough to fail the codeword.
- **With stale CSI, more feedback bits don't help.** At 30 km/h, hold + Type-I (32 bits) had fewer block errors than hold + eType-II (243 bits): 290 vs 344 at −6 dB, p ≈ 1.3 × 10⁻⁶. eType-II describes the old channel in detail; a coarse wideband beam ages more gracefully.

## 2. Compression: SGCS vs. feedback bits

![SGCS vs bits](results/figures/sgcs_vs_bits.png)

| Method | Bits | UMa | UMi | RMa (unseen) |
| --- | ---: | ---: | ---: | ---: |
| Type-I | 32 | 0.669 | 0.651 | 0.746 |
| eType-II-style, L=2, β=1/2 | 73 | 0.720 | 0.768 | 0.863 |
| AI autoencoder v2 (UMa-trained) | 96 | **0.737** | 0.769 | 0.872 |
| eType-II-style, L=6, p_v=1/4, β=1/2 | 189 | 0.778 | 0.850 | 0.908 |
| AI autoencoder v2 (UMa-trained) | 192 | 0.781 | 0.815 | 0.901 |
| **AI autoencoder v2 (UMa+UMi-trained)** | 192 | **0.794** | **0.867** | **0.931** |
| eType-II-style, L=4, p_v=1/2, β=1/2 | 243 | 0.846 | 0.897 | 0.941 |

95% intervals are in `results/compression.csv`. All comparisons claimed below have non-overlapping intervals.

- **Trained on UMa only**, the autoencoder beats the best eType-II at ≤96 bits on UMa (0.737 vs 0.720), only ties at 192 bits, and loses on UMi (0.815 vs 0.850). It had learned UMa, not CSI in general.
- **Trained on UMa+UMi**, the 192-bit model beats eType-II at 189 bits in all three scenarios, including RMa, which it never saw (0.931 vs 0.908). Training diversity fixed the generalization gap.
- **The front end matters.** v1 used one fixed DFT beam grid. v2 first picks the best of 16 rotated grids (4 bits, counted in the payload), as eType-II does. That raised UMa SGCS at 192 bits from 0.735 to 0.781.
- **The codebook's 243-bit setting (p_v = 1/2) is still above every AI model.** No autoencoder was trained at that payload.

## 3. Prediction: one report period ahead

![Prediction by speed](results/figures/prediction_by_speed.png)

| Test set | Hold | AR fixed 4-tap | AR(2) per-UE | **AI predictor** |
| --- | ---: | ---: | ---: | ---: |
| UMa 0–60 km/h | 0.561 | 0.541 | 0.639 | **0.670** |
| UMa 30 km/h | 0.455 | 0.450 | 0.513 | **0.581** |
| UMa 60 km/h | 0.417 | 0.422 | 0.432 | **0.448** |
| UMa 90 km/h (beyond training) | 0.381 | 0.377 | **0.388** | 0.386 |
| UMi 0–60 km/h (unseen) | 0.589 | 0.575 | 0.647 | **0.668** |
| RMa 0–60 km/h (unseen) | 0.670 | 0.659 | 0.778 | **0.790** |

Values are SGCS of the predicted precoder against the true precoder 5 ms later. The AI numbers are from seed 11; seeds 12 and 13 are in `results/prediction_seeds.csv` and differ by ≤ 0.002.

- **The gain shrinks with speed and is gone at 90 km/h.** With 5 ms sampling (200 Hz), Doppler at 60–90 km/h (194–292 Hz) is aliased, so four samples carry too little information.
- **One fixed linear filter is worse than hold.** Prediction has to adapt to each UE's Doppler.

## 4. End-to-end SGCS

| Pipeline (UMa 0–60 km/h) | Bits | SGCS vs. channel at use time |
| --- | ---: | ---: |
| Hold + eType-II (today) | 243 | 0.532 (0.525–0.539) |
| Hold + AI autoencoder v2 | 192 | 0.536 |
| AI prediction + AI autoencoder v2 | 192 | 0.585 |
| **AI prediction + eType-II** | 243 | **0.611 (0.604–0.617)** |

The prediction stage gives most of the gain: about +15% SGCS over today's pipeline (30 km/h: 0.547 vs 0.457, about +20%). The coded BLER in section 1 confirms it.

## Complexity

| Model | Parameters | CPU latency per report (p50) |
| --- | ---: | ---: |
| AI predictor | 122k | 0.58 ms |
| Autoencoder v2, 192 bits | 1.36M encoder + 1.37M decoder | 0.49 ms (encode) |
| eType-II-style encoding (L=4, p_v=1/2) | n/a | 1.53 ms |

These are single-report, batch-1, PyTorch eager timings, so they're indicative only (`results/run_metadata.json`).

## Limitations

- The link-level part is a single-user, rank-1 link with one codeword per UE, a fixed MCS (no link adaptation), and an effective channel that is constant within each subband (the channel is evaluated at subband centres). Throughput is reported as goodput at that MCS.
- The UE knows its effective channel (perfect DMRS estimation). Prediction assumes 20 dB CSI-RS SNR, perfect timing and no processing delay.
- The codebooks follow the structure of TS 38.214 Type-I and Rel-16 eType-II but are simplified (not bit-exact).
- Autoencoders were trained once each. Seed robustness was checked for the predictor only.
- The two-sided model assumes the UE encoder and gNB decoder are trained together. Real deployments face the inter-vendor training problem.

## Reproduce

Or open `notebooks/walkthrough.ipynb` in Colab (quick mode takes about 15 minutes).

```bash
pip install -e .                                   # Python 3.11+
python -m csi_fb.dataset --extra-precoders         # ~15 min on CPU, ~2.3 GB in data/
python -m csi_fb.train_pred --epochs 40            # ~8 min CPU; add --seed 12 / 13 for the seed study
python -m csi_fb.train_ae --latent-dims 16 24 48 96 --epochs 15
python -m csi_fb.train_ae --latent-dims 46 94 --epochs 12 --width 1024 --group-rotation --tag _v2
python -m csi_fb.train_ae --latent-dims 94 --epochs 12 --width 1024 --group-rotation --tag _v2mix \
    --extra-files uma_train_extra_precoders.npy umi_train_extra_precoders.npy
python -m csi_fb.evaluate                          # SGCS results
python -m csi_fb.evaluate_link                     # coded BLER, ~15 min CPU
pytest -q tests
```

## Layout

```text
src/csi_fb/
  dataset.py         38.901 channel generation (UMa, UMi, RMa), port ordering
  metrics.py         dominant eigenvectors, SGCS
  codebook.py        Type-I and eType-II-style baselines
  autoencoder.py     two-sided AI compression model (v1, v2 with beam-group front end)
  predictor.py       hold / AR baselines and the AI predictor
  linklevel.py       LDPC + 16-QAM link, MRC, Wilson and McNemar statistics
  train_ae.py, train_pred.py, evaluate.py, evaluate_link.py
notebooks/           Colab walkthrough
results/             CSVs, figures, run metadata (committed)
docs/                study guide and resume entry
tests/               unit tests (codebook exactness, SGCS, transforms, AR, link helpers)
```

## References

- 3GPP TR 38.843, *Study on AI/ML for NR air interface* (Rel-18): CSI compression and prediction use cases, SGCS KPI.
- 3GPP TS 38.214, Type-I and Rel-16 enhanced Type-II codebooks.
- 3GPP TS 38.212, NR LDPC channel coding.
- Sionna: https://nvlabs.github.io/sionna/
- C.-K. Wen, W.-T. Shih, S. Jin, "Deep Learning for Massive MIMO CSI Feedback" (CsiNet), IEEE WCL 2018.
