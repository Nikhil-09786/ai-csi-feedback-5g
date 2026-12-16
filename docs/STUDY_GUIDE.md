# Study guide: AI CSI feedback (compression + prediction)

Read this with the code open. Each section ends with the file where the idea lives.

## 1. Why CSI feedback exists

In FDD the downlink and uplink use different frequencies, so the gNB cannot measure the downlink channel itself. The loop is:

1. The gNB sends **CSI-RS** pilots from each of its 32 ports.
2. The UE measures the channel `H` (2 UE antennas x 32 ports) on each subband.
3. The UE computes the best **precoder** (beamforming vector) and sends a compressed description back over the uplink. That is the CSI report.
4. The gNB rebuilds the precoder and uses it for the next downlink transmissions.

Two things go wrong: **the report has limited bits** (compression loss), and **the channel keeps changing** between measurement and use (ageing). This project attacks both with AI and measures each against the conventional 3GPP way.

## 2. The precoder we feed back

For rank 1, the best precoder on a subband is the **dominant eigenvector** of `H^H H`, which is the first right singular vector of `H`. It points the transmit energy in the direction the UE receives best.

Eigenvectors are only defined up to a phase (`v` and `e^{jθ} v` are equally good). We fix the phase so that the strongest port is real and positive in every subband, which keeps neighbouring subbands smooth. Code: `metrics.py: dominant_eigenvectors`.

## 3. SGCS: the metric 3GPP uses

`SGCS = |v^H v_hat|^2 / (|v|^2 |v_hat|^2)`: squared cosine between the true and reconstructed precoders. 1 = perfect, 0 = orthogonal. It ignores phase, which is exactly the right invariance. TR 38.843 uses SGCS as the intermediate KPI for AI CSI compression and prediction. Code: `metrics.py: sgcs`.

## 4. The conventional baselines (codebooks)

**Type-I** (`codebook.py: type1`): pick one 2-D DFT beam from an oversampled grid of 16 x 16 = 256 (8 bits). Per subband, send a QPSK co-phase between the two polarizations (2 bits). With 12 subbands that's 32 bits. Cheap but coarse.

**Rel-16 eType-II** (`codebook.py: etype2`):
1. Pick an orthogonal group of DFT beams and the **L strongest beams** per polarization. Now the precoder is a combination of 2L beams.
2. The 2L combination coefficients change smoothly across the 12 subbands, so take a **DFT across subbands** and keep only the **M strongest taps**. This is the delay-domain compression.
3. Of the 2L x M coefficients, report only the **K0 strongest** (a bitmap says which), each with a 3-bit amplitude and a 4-bit (16-PSK) phase.

The paramCombination (L, p_v, beta) sets how many bits that costs. We evaluate the 8 combinations, from 51 to about 250 bits. This is a simplified, transparent implementation, not bit-exact to TS 38.214; say so if asked.

## 5. The AI compression model (two-sided autoencoder)

`autoencoder.py`. The **encoder** runs at the UE and the **decoder** at the gNB, and the bits between them are the CSI report. That's why 3GPP calls it a two-sided model.

- Input is moved to the **angular-delay domain** (DFT over ports, then over subbands), where the energy is concentrated in a few bins. That's the same idea eType-II uses with its beams and taps, but here a network learns what to keep.
- The encoder outputs `latent_dim` numbers in (0, 1); each is quantized to 2 bits, so the payload is exactly `2 x latent_dim` bits.
- Rounding has zero gradient, so training uses the **straight-through estimator**: forward pass uses the rounded value, backward pass pretends rounding was identity.
- Loss = `1 - SGCS`, so it optimizes the metric directly.

Interview point: two-sided models raise a **real-world problem**. The UE vendor's encoder and the network vendor's decoder must match. 3GPP spent much of Rel-18/19 on this "inter-vendor collaboration" issue. Know that it exists.

## 6. CSI prediction (ageing)

`predictor.py`. At 30 km/h and 3.5 GHz the Doppler is about 97 Hz, so in one 5 ms report period the channel phase rotates by about half a cycle. Our data shows the precoder's SGCS against its 5 ms-old version drops to about 0.46 at 30 km/h. **Reusing the last report (hold) is already a big loss** before any compression happens.

Methods, all given the same 4 noisy past measurements (CSI-RS SNR 20 dB):
- **Hold**: no prediction.
- **Fixed AR (4 taps)**: one linear filter for everyone, fitted on training data. It can't adapt to each user's speed.
- **Per-UE AR(2)**: fits a 2-tap linear predictor to *this* UE's own history, so it adapts to its Doppler. This is a strong classical baseline.
- **AI predictor**: in the beam domain, a shared MLP encodes each (UE-antenna, beam) pair's history across subbands. A pooled **context** vector lets all pairs share information such as the UE's speed. It normalizes scale and phase, predicts a correction to the last measurement, and starts training exactly at "hold".

Why it can work: the channel is a sum of paths, each rotating at its own Doppler frequency. A model that sees several samples can estimate those rotations and extrapolate. Hold cannot do this at all, and one fixed filter can only do it on average.

## 7. Generalization (what 3GPP worries about)

Training is on UMa at 0–60 km/h. We test on:
- UMa 30 and 60 km/h, inside the training range;
- UMa 90 km/h, **beyond the training speeds**;
- UMi, a **scenario the models never saw**.

If you're asked "does it generalize?", answer from these numbers, not from hope.

## 8. Honest limitations (say these before they're asked)

- Link-level simulation of channels only; no scheduler, no multi-user interference, no real hardware.
- Precoders use one frequency per subband (the subband centre), not a covariance over the whole subband.
- Codebooks are simplified implementations of the 3GPP structure.
- Prediction assumes perfect timing and 20 dB measurement SNR, with no CSI processing delay.
- SGCS is an intermediate KPI; throughput would need a full link (next step: feed these precoders into a Sionna PDSCH link).

## 9. Questions to practice

1. Why does eType-II use a DFT across subbands?
2. Why does the autoencoder work in the angular-delay domain?
3. What is the straight-through estimator and why is it needed?
4. Why is SGCS phase-invariant, and why do we want that?
5. Why is a fixed linear predictor worse than a per-UE one?
6. What breaks if the UE's encoder and the gNB's decoder come from different vendors?
7. Why does Doppler aliasing (5 ms sampling = 200 Hz) make prediction at 90 km/h hard?

## 10. Your results, as interview answers

**"What did you find?"**
"Prediction was the bigger win. At 30 km/h, holding the last report gives SGCS 0.455. My predictor reaches 0.581, against 0.514 for a per-UE AR(2) fit. Put in front of a standard eType-II codebook, it lifted the end-to-end SGCS by about 15% on mixed-speed UMa. The autoencoder beat eType-II only around 96 bits in the training scenario (0.737 vs 0.720) and tied at 192 bits."

**"Does it generalize?"**
"Partly. The predictor stayed best on UMi, which it never saw (0.668 vs 0.648 for AR). Its gain was gone at 90 km/h, beyond its training range. The autoencoder lost its edge on UMi; at 192 bits the codebook won 0.850 to 0.815. A codebook is model-free, so it doesn't overfit a scenario."

**"Why did adding the beam-group selection help the autoencoder?"**
"DFT beams on a fixed grid leak energy when the true direction falls between beams. Picking the best of 16 rotated orthogonal grids raised the energy in the top 8 beams from 92.5% to 96.4%. That's a sparser input for the network. It cost 4 bits, counted in the payload, and raised SGCS from 0.735 to 0.781 at 192 bits."

**"Why does prediction stop helping at 90 km/h?"**
"Reports every 5 ms means 200 Hz sampling. At 3.5 GHz, 90 km/h gives 292 Hz maximum Doppler, so path rotations alias. With only 4 samples there's too little information to separate them. Shorter CSI-RS periodicity or more history would help."

**"What would you do next?"**
"Feed these precoders into a link-level PDSCH simulation for throughput. Train the predictor and autoencoder jointly. Train on mixed UMa/UMi. Test several seeds and the 3GPP inter-vendor training options."
