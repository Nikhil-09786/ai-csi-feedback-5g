# Resume entry

**AI CSI Feedback for 5G NR (Compression + Prediction)** | Python, PyTorch, NVIDIA Sionna | [github.com/Nikhil-09786/ai-csi-feedback-5g](https://github.com/Nikhil-09786/ai-csi-feedback-5g)

- Built a 3GPP 38.901 (UMa/UMi) FDD CSI-feedback testbed with 32-port gNB, 12 subbands and 5 ms reporting; implemented Type-I and Rel-16 eType-II-style codebook baselines and evaluated with the 3GPP SGCS metric.
- Trained a UE-side neural CSI predictor that raised next-report SGCS from 0.455 (hold) and 0.514 (per-UE AR) to 0.581 at 30 km/h; with eType-II feedback it lifted end-to-end SGCS by ~15% over today's pipeline.
- Designed a two-sided autoencoder with a beam-group front end that beat eType-II at ~96 bits (SGCS 0.737 vs 0.720) in-distribution. Showed the gain vanished on unseen UMi channels and that prediction gains fade beyond trained speeds.

## Short version (one line, if space is tight)

AI CSI compression + prediction on 3GPP 38.901 channels (Sionna, PyTorch): +15% end-to-end SGCS over eType-II with hold; analysed generalization to unseen scenarios and speeds.

## Say this if asked about the results

"The AI predictor gave the clear gain. The autoencoder beat the codebook only around 96 bits in the training scenario and tied or lost elsewhere, especially on UMi. That matches why 3GPP made CSI prediction normative in Rel-19 before compression."
