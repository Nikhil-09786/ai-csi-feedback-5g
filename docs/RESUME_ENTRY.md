# Resume entry

**AI CSI Feedback for 5G NR (Compression + Prediction)** | Python, PyTorch, NVIDIA Sionna | [github.com/Nikhil-09786/ai-csi-feedback-5g](https://github.com/Nikhil-09786/ai-csi-feedback-5g)

- Built a 3GPP 38.901 (UMa/UMi/RMa) FDD CSI-feedback testbed (32-port gNB, 12 subbands, 5 ms reports) with Type-I/Rel-16 eType-II-style baselines, SGCS and coded LDPC/16-QAM BLER evaluation.
- Trained a UE-side neural CSI predictor that cut the SNR needed for 10% BLER by 1.2 dB vs. today's hold + eType-II pipeline at 30 km/h (0.7 dB vs. AR prediction; paired McNemar p < 10⁻²⁰), robust across 3 seeds.
- Designed a two-sided CSI autoencoder with a beam-group front end; with UMa+UMi training it beat eType-II at ~190 bits on all scenarios incl. unseen RMa (SGCS 0.931 vs 0.908).

## Short version (one line)

AI CSI prediction + compression on 3GPP 38.901 channels (Sionna, PyTorch): 1.2 dB lower SNR for 10% BLER than eType-II with hold; analysed generalization across UMa/UMi/RMa and speed.

## If asked about the results

"Prediction gave the clear link-level gain. Compression only beat the codebook once I trained on more than one scenario, and stale CSI was the biggest loss of all: with 5 ms-old CSI at 30 km/h, even 32-bit Type-I beat 243-bit eType-II."
