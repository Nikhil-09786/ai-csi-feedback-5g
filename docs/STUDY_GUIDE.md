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

Training is on UMa at 0–60 km/h (and, for one autoencoder, UMa+UMi). We test on:
- UMa 30 and 60 km/h, inside the training range;
- UMa 90 km/h, **beyond the training speeds**;
- UMi, unseen by every model except the mixed-trained autoencoder;
- RMa (rural macro), **never used to train any model**.

If you're asked "does it generalize?", answer from these numbers, not from hope.

## 8. Honest limitations (say these before they're asked)

- Link-level simulation of channels only; no scheduler, no multi-user interference, no real hardware.
- Precoders use one frequency per subband (the subband centre), not a covariance over the whole subband.
- Codebooks are simplified implementations of the 3GPP structure.
- Prediction assumes perfect timing and 20 dB measurement SNR, with no CSI processing delay.
- The coded link (section 11) is single-user, rank 1, fixed MCS, with the channel constant within each subband and perfect effective-channel knowledge at the UE.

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

## 11. Coded link-level BLER (why SGCS isn't the end of the story)

`linklevel.py`, `evaluate_link.py`. SGCS says how close a precoder is to the ideal one. BLER says whether the data gets through. The simulated chain:

1. 768 info bits → 5G NR LDPC encoder (rate 1/2) → 1,536 bits → 16-QAM → 384 symbols, 32 on each subband.
2. The gNB precodes with `w` (from the pipeline under test). The symbols go through the **true** channel `H` 5 ms after the last CSI measurement.
3. The UE combines its 2 antennas with MRC: `x_hat = g^H y / ||g||^2`, where `g = H w`. Every symbol then sees SNR `||H w||^2 / N0`. That's the beamforming gain times the per-RE SNR.
4. APP demapper → LLRs → LDPC decoder (20 iterations) → block error if any info bit is wrong.

**SNR axis:** per-RE SNR *before* beamforming gain. A better precoder shifts the BLER curve left, so "how many dB to the left" is the headline number.

**Paired statistics:** every pipeline sees the same bits and noise, so you can compare them UE by UE. McNemar's test counts only the UEs where one pipeline failed and the other didn't. That's far more sensitive than comparing two error rates with separate intervals.

**Why the BLER gap (~4 dB to perfect) is bigger than the mean gain loss (~2–2.7 dB):** a codeword spans all subbands. If stale CSI puts one subband into a deep fade, its LLRs are garbage and the whole block can fail. The average gain hides those bad subbands; BLER doesn't.

**Why 32-bit Type-I beat 243-bit eType-II with stale CSI:** eType-II spends its bits describing the channel's fine structure across subbands and beams. After 5 ms at 30 km/h that structure has changed. Type-I only describes the broad direction, which changes more slowly. Fine detail about an old channel is worth less than you'd think. That's the strongest argument for prediction.

## 12. Generalization: what fixed it

The UMa-only autoencoder beat eType-II on UMa at ~96 bits but lost on UMi at 192 bits (0.815 vs 0.850). Adding UMi users to training (same model, same bits) gave 0.867 on UMi, and **0.931 on RMa**, which it never saw, beating eType-II at 189 bits (0.908). Lesson: a learned compressor is only as general as its training data. The codebook is model-free, so it needs no training data at all. That is why 3GPP cares so much about dataset diversity and model monitoring.

## 13. Updated interview answers

**"Did it actually improve the link?"**
"Yes. At 30 km/h, AI prediction + eType-II needed about 1.2 dB less SNR for 10% BLER than today's hold + eType-II, and about 0.7 dB less than per-UE AR(2) prediction. At −6 dB it had 215 block errors out of 1,000 against 344; McNemar's paired test gives p around 10^-24."

**"How do you know the predictor isn't a lucky run?"**
"I trained it with 3 seeds; SGCS differed by at most 0.002 on every test set, including unseen RMa."

**"Your autoencoder lost on UMi at first. What did you do?"**
"I trained the same model on UMa+UMi. It then beat eType-II at about 190 bits on UMa, UMi and on RMa, a scenario no model saw. The codebook's 243-bit setting is still better; I didn't train an AI model at that payload."
