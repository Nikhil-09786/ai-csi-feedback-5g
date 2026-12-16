# AI CSI Feedback for 5G NR: Compression and Prediction

Can AI improve the CSI a gNB actually has when it beamforms? This project measures it against 3GPP-style codebooks on 3GPP TR 38.901 channels, using the evaluation metric 3GPP uses (SGCS), and reports where AI helps and where it doesn't.

The project covers the two halves of the problem studied in 3GPP Rel-18/19 "AI/ML for the NR air interface":

1. **CSI compression.** A two-sided autoencoder (encoder at the UE, decoder at the gNB) is compared with Type-I and Rel-16 eType-II-style codebooks, measuring SGCS against feedback bits.
2. **CSI prediction.** A UE-side neural predictor forecasts the channel at the next report (+5 ms) from the last four noisy measurements. It is compared with "hold the last report" and two linear predictors.

Then both are combined end-to-end: how good is the precoder the gNB reconstructs, compared with the true channel *at the time it's used*?

## Setup

| | |
| --- | --- |
| Channel model | Sionna 2.2.1, 3GPP TR 38.901 UMa (training) and UMi (unseen test), downlink, 3.5 GHz, outdoor UEs |
| gNB array | 4 x 4 dual-polarized panel: 32 CSI-RS ports (N1 = N2 = 4) |
| UE | 2 antennas (one dual-polarized element) |
| Band | 48 PRBs at 30 kHz SCS, 12 subbands of 4 PRBs |
| CSI | Rank 1; precoder = dominant eigenvector per subband |
| Reports | 5 ms period; 6 consecutive reports per UE sequence |
| Speeds | Training 0–60 km/h; tests at 30, 60 and 90 km/h (beyond training) |
| Prediction input | Last 4 measurements at CSI-RS SNR 20 dB |
| Data | UMa training: 16k sequences + 96k extra users for the autoencoder (seeds separate from all test sets); 2,000 test sequences per set |

## Results

All numbers are from `results/*.csv`. Intervals are 95% normal-approximation intervals over test samples.

### 1. Compression: SGCS vs. feedback bits

![SGCS vs bits](results/figures/sgcs_vs_bits.png)

| Method (UMa test) | Bits | SGCS |
| --- | ---: | ---: |
| Type-I | 32 | 0.669 |
| eType-II-style, L=2, β=1/2 | 73 | 0.720 |
| eType-II-style, L=4, β=1/4 | 89 | 0.707 |
| **AI autoencoder v2** | **96** | **0.737 (0.729–0.744)** |
| eType-II-style, L=6, p_v=1/4, β=1/2 | 189 | 0.778 (0.773–0.784) |
| **AI autoencoder v2** | **192** | **0.781 (0.774–0.788)** |
| eType-II-style, L=4, p_v=1/2, β=1/2 | 243 | 0.846 |

- **Around 96 bits, in the training scenario, AI beats the codebook:** 0.737 vs 0.720, the best eType-II at or below 96 bits, with non-overlapping intervals.
- **At 192 bits it only ties** eType-II at 189 bits. The codebook's 243-bit setting (0.846) is above anything the AI models were trained for.
- **In the unseen UMi scenario, the AI advantage disappears.** At 96 bits the two tie (0.769 vs 0.768). At 192 bits the codebook wins (0.850 vs 0.815). The codebook is model-free, so it doesn't care which scenario it's in; the autoencoder learned UMa. This is the generalization problem 3GPP spent much of Rel-18/19 on.
- **The front end matters.** v1 used one fixed DFT beam grid. v2 first picks the best of 16 rotated grids (4 bits of side information, counted in the payload), as eType-II does. That raised SGCS from 0.735 to 0.781 at 192 bits.

### 2. Prediction: one report period ahead

![Prediction by speed](results/figures/prediction_by_speed.png)

| Test set | Hold | AR fixed 4-tap | AR(2) per-UE | **AI predictor** |
| --- | ---: | ---: | ---: | ---: |
| UMa 0–60 km/h | 0.561 | 0.541 | 0.639 | **0.670** |
| UMa 30 km/h | 0.455 | 0.450 | 0.514 | **0.581** |
| UMa 60 km/h | 0.417 | 0.422 | 0.432 | **0.448** |
| UMa 90 km/h (beyond training) | 0.381 | 0.377 | **0.388** | 0.386 |
| UMi 0–60 km/h (unseen scenario) | 0.589 | 0.575 | 0.648 | **0.668** |

Values are SGCS of the predicted precoder against the true precoder 5 ms later. NMSE is in `results/prediction.csv`.

- **Without prediction, ageing is already the dominant error.** At 30 km/h, holding the last report gives SGCS 0.455, which is lower than any compression scheme above.
- **The AI predictor is best at 30 km/h** (0.581 vs 0.514 for the per-UE AR(2) fit), and on the mixed-speed and unseen-UMi tests.
- **Its advantage shrinks with speed and is gone at 90 km/h**, which is beyond its training range. With 5 ms sampling (200 Hz), Doppler at 60–90 km/h (194–292 Hz) is aliased, so the history carries less usable information.
- **One fixed linear filter is worse than hold.** Prediction has to adapt to each UE's Doppler.

### 3. End-to-end: what the gNB has when it transmits

| Pipeline (UMa 0–60 km/h) | Bits | SGCS vs. channel at use time |
| --- | ---: | ---: |
| Hold + eType-II (today) | 243 | 0.532 (0.525–0.539) |
| Hold + AI autoencoder v2 | 192 | 0.536 |
| AI predictor + AI autoencoder v2 | 192 | 0.585 |
| **AI predictor + eType-II** | 243 | **0.611 (0.604–0.617)** |

At 30 km/h, AI prediction + eType-II reaches 0.546 vs. 0.457 today. **The bigger win is prediction, not compression.** Adding the AI predictor in front of a standard codebook improved SGCS by about 15% (30 km/h: about 19%). Swapping the codebook for an autoencoder changed little. See `results/end_to_end.csv` for 30 and 60 km/h.

### Complexity

| Model | Parameters | CPU latency per report (p50) |
| --- | ---: | ---: |
| AI predictor | 122k | 0.52 ms |
| Autoencoder v2, 192 bits | 1.36M encoder + 1.37M decoder | 0.81 ms (encode) |
| eType-II-style encoding (L=4, p_v=1/2) | n/a | 1.30 ms |

These are single-report, batch-1, PyTorch eager timings, so they're indicative only (`results/run_metadata.json`).

## Limitations

- These are channel-level simulations. SGCS is an intermediate KPI; throughput would need a full link-level chain (next step: feed these precoders into a Sionna PDSCH link).
- Each subband uses the precoder at its centre frequency, not a subband covariance.
- The codebooks follow the structure of TS 38.214 Type-I and Rel-16 eType-II but are simplified (not bit-exact).
- Prediction assumes 20 dB CSI-RS SNR, perfect timing, and no processing delay.
- Each model was trained once (one seed), and there is one test draw per set.
- The two-sided model assumes the UE encoder and gNB decoder are trained together. Real deployments face the inter-vendor training problem.

## Reproduce

```bash
pip install -e .                                   # Python 3.11+
python -m csi_fb.dataset --extra-precoders         # ~6 min on CPU, ~1.5 GB in data/
python -m csi_fb.train_pred --epochs 40            # ~8 min CPU
python -m csi_fb.train_ae --latent-dims 16 24 48 96 --epochs 15
python -m csi_fb.train_ae --latent-dims 46 94 --epochs 12 --width 1024 --group-rotation --tag _v2
python -m csi_fb.evaluate                          # writes results/
pytest -q tests
```

## Layout

```text
src/csi_fb/
  dataset.py       38.901 channel generation (Sionna), port ordering
  metrics.py       dominant eigenvectors, SGCS
  codebook.py      Type-I and eType-II-style baselines
  autoencoder.py   two-sided AI compression model (v1, v2)
  predictor.py     hold / AR baselines and the AI predictor
  train_ae.py, train_pred.py, evaluate.py
results/           CSVs, figures, run metadata (committed)
docs/              study guide and resume entry
tests/             unit tests (codebook exactness, SGCS, transforms, AR)
```

## References

- 3GPP TR 38.843, *Study on AI/ML for NR air interface* (Rel-18): CSI compression and prediction use cases, SGCS KPI.
- 3GPP TS 38.214, Type-I and Rel-16 enhanced Type-II codebooks.
- Sionna: https://nvlabs.github.io/sionna/
- C.-K. Wen, W.-T. Shih, S. Jin, "Deep Learning for Massive MIMO CSI Feedback" (CsiNet), IEEE WCL 2018.
