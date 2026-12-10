# PATHOS-TTS: Path-Specific Causal Emotion Editing through Instruction Planning and Native Acoustic Conditioning

[![Paper](https://img.shields.io/badge/AAAI--27-Accepted-blue)](#citation)
[![License](https://img.shields.io/badge/License-Apache_2.0-green.svg)](LICENSE)

Official code, five-field weak-supervision protocol, dataset split manifests, and evaluation suite for our **AAAI-27** paper:

> **PATHOS-TTS: Path-Specific Causal Emotion Editing through Instruction Planning and Native Acoustic Conditioning**  
> Zixun Sun$^{1,2}$, Ruisi Ye$^2$, Zikai Huang$^2$, Zhou Zhao$^1$, Mingye Xu$^2$  
> $^1$Zhejiang University, $^2$Tencent  
> `{zixunsun, ruisiye, zikaihuang, kevinmyxu}@tencent.com`, `zhaozhou@zju.edu.cn`

---

## 1. Overview

Token-based text-to-speech (TTS) systems achieve strong naturalness and speaker similarity, yet emotion instructions often produce limited vocal differences when the text and reference speaker are held fixed. **PATHOS-TTS** traces this gap to two breakpoints along the vocal-production chain:
1. **Planning breakpoint ($\mathrm{do}(H = H_e)$)**: A single emotion label underspecifies delivery in context, and instruction prefixes alone attenuate before reaching deep speech-token generation blocks.
2. **Realization breakpoint ($\mathrm{do}(U = U_e)$)**: The speech decoder (Flow/DiT) consumes a reference-derived utterance condition $U_N$ (192-d CAM++ embedding) that entangles speaker traits with source-utterance affect and voice quality.

**PATHOS-TTS** places complementary interventions at both native interfaces without adding an auxiliary acoustic conditioning branch:
- **Planning Path (`src/planner/`)**:
  - **Five-Field Weak Supervision**: Frozen `emotion2vec` and `Qwen3-Omni` extract a structured specification $Q_e = (Q_{\mathrm{sc}}, Q_{\mathrm{act}}, Q_{\mathrm{prag}}, Q_{\mathrm{pro}}, e)$ covering *scene*, *speech act*, *pragmatic mode*, *prominence*, and *affect*.
  - **Delivery-Depth Injection**: Encodes the terminal `<|endofprompt|>` hidden state $\mathbf{s}_{\mathrm{EOP}}$ into an 896-d intent vector $\mathbf{z} = \operatorname{Enc}_\omega(\mathbf{s}_{\mathrm{EOP}})$ and modulates the final 8 transformer blocks via zero-initialized gated AdaLN-style affine transformations.
  - **Affect-Counterfactual Ranking (CF-NLL)**: Pairs each factual instruction $Q^+$ with an affect-swapped counterfactual $Q^-$ under fixed text, context fields, and ground-truth tokens, optimizing $\mathcal{L}_{\mathrm{plan}} = \mathcal{L}_{\mathrm{AR}} + \lambda_{\mathrm{cf}} [\rho + \ell(H; X, Q^+) - \ell(H; X, Q^-)]_+$ ($\rho = 0.2, \lambda_{\mathrm{cf}} = 1.0$).
- **Realization Path (`src/flow_warp/`)**:
  - **Native-Condition Transport**: A residual network $W_\psi$ maps the neutral/reference CAM++ embedding $U_N \in \mathbb{R}^{192}$ and target affect $e$ to a transported condition $U_e = \operatorname{Norm}(U_N + W_\psi(U_N, e))$ on the unit sphere, preserving the native $192 \rightarrow 80$ projection consumed by Flow.
  - **Two-Stage Matched Supervision**: $W_\psi$ is first trained with $\mathcal{L}_{\mathrm{map}} = 1 - \cos(U_e, U_T) + \lambda_{\mathrm{mse}} \lVert U_e - U_T \rVert_2^2$ on verified synthetic and real neutral-to-target pairs, then frozen while lightweight Flow LoRA adapters ($r=4, \alpha=8$) adapt the conditional flow-matching readout $\mathcal{L}_{\mathrm{CFM}}(\mathbf{m}_T \mid H, U_e)$.

---

## 2. Main Results Summary

### 2.1 Multi-Backbone Comparison on Held-Out ESD (536 Matched Pairs)

| Backbone | Variant | TAA $\uparrow$ | Macro-F1 $\uparrow$ | TAP $\uparrow$ | $A_e$ $\uparrow$ | $S_{\mathrm{rel}}$ $\uparrow$ | E-SIM $\uparrow$ | WER $\downarrow$ | SpkSim $\uparrow$ | Emo-MOS $\uparrow$ | Nat-MOS $\uparrow$ | Spk-MOS $\uparrow$ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **CosyVoice3** | Official instruction | 0.348 | 0.404 | 0.351 | 0.818 | 0.069 | 0.578 | 0.049 | **0.919** | 2.62 | 3.38 | 3.60 |
| | CoCoEmo | 0.137 | 0.208 | 0.136 | 0.514 | 0.051 | 0.692 | 0.059 | 0.891 | 2.45 | 3.24 | 3.69 |
| | **PATHOS-TTS (Ours)** | **0.694** | **0.788** | **0.693** | **0.934** | **0.550** | **0.800** | **0.040** | 0.890 | **3.71** | **3.63** | **3.70** |
| **IndexTTS2** | Official instruction | 0.548 | 0.490 | 0.548 | 0.874 | 0.487 | 0.805 | **0.045** | 0.890 | 3.53 | 3.24 | 2.77 |
| | CoCoEmo | 0.141 | 0.235 | 0.140 | 0.549 | 0.167 | 0.704 | 0.046 | 0.889 | 2.66 | 3.30 | **4.05** |
| | **PATHOS-TTS (Ours)** | **0.703** | **0.772** | **0.694** | **0.928** | **0.755** | **0.835** | 0.048 | **0.901** | **3.71** | **3.68** | 3.13 |
| **Qwen3-TTS** | Official instruction | 0.144 | 0.205 | 0.143 | 0.802 | 0.020 | 0.666 | 0.043 | **0.895** | 3.03 | 3.50 | 3.88 |
| | **PATHOS-TTS (Ours)** | **0.218** | **0.274** | **0.217** | **0.873** | **0.024** | **0.693** | **0.041** | 0.890 | **3.28** | **3.66** | **3.93** |

### 2.2 Matched $2 \times 2$ Path Decomposition on CosyVoice3 (`NN` / `NT` / `TN` / `TT`)

| Path Cell | Planner ($H$) | Condition ($U$) | Prompt | TAA $\uparrow$ | Macro-F1 $\uparrow$ | TAP $\uparrow$ | $A_e$ $\uparrow$ | E-SIM $\uparrow$ | WER $\downarrow$ | SpkSim $\uparrow$ | SDHR $\uparrow$ |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **NN** | Unadapted ($H_{\mathrm{un}}$) | Native ($U_{\mathrm{nat}}$) | instr. | 0.139 | 0.204 | 0.142 | 0.595 | 0.584 | 0.040 | **0.924** | 10/16 (0.625) |
| **NT** | Unadapted ($H_{\mathrm{un}}$) | Transported ($U_{\mathrm{tr}}$) | instr. | 0.291 | 0.356 | 0.289 | 0.783 | 0.623 | **0.039** | 0.861 | 14/16 (0.875) |
| **TN** | Adapted ($H_{\mathrm{ad}}$) | Native ($U_{\mathrm{nat}}$) | instr. | 0.576 | 0.678 | 0.577 | 0.919 | 0.759 | 0.042 | 0.874 | **15/16 (0.938)** |
| **TT** | Adapted ($H_{\mathrm{ad}}$) | Transported ($U_{\mathrm{tr}}$) | instr. | **0.694** | **0.788** | **0.693** | **0.934** | **0.800** | 0.040 | 0.890 | **15/16 (0.938)** |

---

## 3. Repository Structure

```text
PATHOS-TTS/
├── README.md                                   # Project overview, main tables, and quickstart
├── REPRODUCIBILITY.md                          # Reproducibility protocol, hardware gates, and step-by-step commands
├── LICENSE                                     # Apache-2.0 License
├── CITATION.cff                                # Citation metadata
├── requirements.txt                            # Python dependencies for training, synthesis, and evaluation
├── configs/
│   ├── cosyvoice3_pathos_adapter.yaml          # HyperPyYAML config for CosyVoice3 LM + Flow (+ LoRA + SpkEmotionWarp)
│   ├── planner_depth_cf_config.json            # Planner hyperparameters (LoRA r=8/alpha=16, Depth Injector, CF-NLL)
│   ├── spk_emotion_warp_d0_config.json         # Stage-1 compact D0 warp config & session-disjoint generalization metadata
│   └── spk_emotion_warp_deep_config.json       # Stage-1 Deep 4-block residual warp config (8.87M params)
├── prompts_and_schema/
│   ├── README.md                               # Documentation of the five-field schema & Qwen3-Omni prompts
│   ├── five_field_vocabularies.json            # Controlled vocabularies & bilingual surface mappings for Q=(scene, act, prag, pro, affect)
│   ├── qwen3_omni_prompts.json                 # Exact prompts for training-time extraction and audio-only evaluation
│   ├── causal_sidecar.py                       # Deterministic schema validator & sidecar builder
│   └── stage5_export_cosyvoice_v2.py           # Deterministic five-field -> natural-language instruction renderer
├── data_manifests/
│   ├── README_DATASETS.md                      # Corpus acquisition (ESD, Emilia, EmotionTalk, LibriSpeech) & preprocessing
│   ├── dataset_filtering_stats.json            # Corpus statistics, Stage-C e2v>=0.70 gate counts, and split hashes
│   ├── esd_test536_pairs.jsonl                 # Frozen held-out ESD benchmark manifest (536 matched neutral-to-target pairs + seeds)
│   ├── emilia64_capacity_pairs.jsonl           # Frozen 64-pair Emilia same-example capacity manifest
│   └── emilia64_build_report.json              # Selection criteria and probability statistics for Emilia-64
└── src/
    ├── planner/
    │   ├── depth_injector.py                   # Delivery-Depth Injector (<|endofprompt|> encoder + 8-layer gated AdaLN modulation)
    │   ├── counterfactual_ranking.py           # Affect-Counterfactual Ranking Loss (CF-NLL) & counterfactual instruction sampler
    │   └── planner_train_step.py               # Joint LoRA + DepthInjector + CF-NLL training & sampling wrapper
    ├── flow_warp/
    │   ├── spk_emotion_warp.py                 # SpkEmotionWarp (D0), SpkEmotionWarpDeep (4-block), and SpkEmotionWarpD1 modules
    │   ├── train_spk_warp_stage1.py            # Stage-1 CAM++ condition transport trainer with session-clustered bootstrap CI
    │   ├── flow_warp_infer.py                  # Deployable P7FlowWarpSynthesizer (24 kHz synthesis for NN/NT/TN/TT)
    │   ├── export_lm_input.py                  # Exporter for matched 2x2 factorial evaluation inputs
    │   └── cosyvoice_ext/
    │       ├── lora.py                         # Dependency-free LoRA injection for CosyVoice3 LM and Flow DiT
    │       └── flow_p7_patch.py                # Native-condition warp integration into CausalMaskedDiffWithDiT
    ├── data_pipeline/
    │   ├── filter_stage_c_replaced.py          # Stage-C synthetic pair filter (replaced=true & positive target margin)
    │   ├── e2v_gate.py                         # Neutral-synthesis de-emotionalization & target-confidence gate
    │   └── compute_f0_delta.py                 # Paired F0 and prosodic displacement extractor
    └── eval/
        ├── eval_factorial_2x2.py               # Matched 2x2 factorial evaluator (TAA, Macro-F1, TAP, TM, S_sep, S_rel, A_e + bootstrap)
        ├── eval_ser_metrics.py                 # E-SIM, SER accuracy, and neutral-to-target probability shift matrix
        ├── eval_qwenomni_judge.py              # Emotion2vec-independent Qwen3-Omni audio-only & multimodal judge
        ├── eval_sdhr_16cells.py                # Strict DSP Hit Rate (SDHR) over 16 affect-descriptor cells (Wilcoxon + Holm)
        └── eval_quality_guardrails.py          # WER (Whisper), CER (Paraformer), and SpkSim (WavLM / CAM++) evaluator
```

---

## 4. Quickstart

### 4.1 Environment Setup

```bash
conda create -n pathos-tts python=3.10 -y
conda activate pathos-tts
pip install -r requirements.txt
```

Set the environment variables pointing to your local dataset and pretrained backbone directories (no hardcoded absolute paths are used in this repository):

```bash
export PATHOS_DATA_ROOT=/path/to/datasets
export PATHOS_CKPT_ROOT=/path/to/checkpoints
export COSYVOICE_REPO=/path/to/CosyVoice
```

### 4.2 Render Five-Field Instructions from Sidecar Annotations

```bash
python3 prompts_and_schema/stage5_export_cosyvoice_v2.py \
  --manifest "${PATHOS_DATA_ROOT}/esd/train_manifest.tsv" \
  --sidecar-dir "${PATHOS_DATA_ROOT}/esd/causal_sidecars" \
  --out-dir "${PATHOS_DATA_ROOT}/esd/cosyvoice3_export" \
  --train-wrapper cv3
```

### 4.3 Train Stage-1 Native-Condition Transport ($W_\psi$)

```bash
# Train the adopted Deep 4-block residual warp (width=1024, tag_dim=64, 4 blocks)
python3 src/flow_warp/train_spk_warp_stage1.py \
  --manifest "${PATHOS_DATA_ROOT}/stage_c/p8_manifest.jsonl" \
  --neutral-spk "${PATHOS_DATA_ROOT}/stage_c/data_dir/neutral/spk2embedding.pt" \
  --target-spk "${PATHOS_DATA_ROOT}/stage_c/data_dir/target/spk2embedding.pt" \
  --arch deep --hidden-dim 1024 --tag-dim 64 --n-blocks 4 \
  --lr 3e-4 --warmup-steps 500 --epochs 120 \
  --dev-by session --bootstrap-iters 2000 \
  --out-dir "${PATHOS_CKPT_ROOT}/stage1_deep_warp"
```

### 4.4 Run Matched $2 \times 2$ Factorial Synthesis and Evaluation (`NN` / `NT` / `TN` / `TT`)

```bash
python3 src/eval/eval_factorial_2x2.py \
  --mode all \
  --split test \
  --esd-root "${PATHOS_DATA_ROOT}/cv3_esd_pilot" \
  --cosyvoice-repo "${COSYVOICE_REPO}" \
  --config configs/cosyvoice3_pathos_adapter.yaml \
  --flow-ckpt "${PATHOS_CKPT_ROOT}/flow_lora/epoch_29_whole.pt" \
  --stage1-ckpt "${PATHOS_CKPT_ROOT}/stage1_deep_warp/spk_emotion_warp_stage1.pt" \
  --hift-ckpt "${PATHOS_CKPT_ROOT}/Fun-CosyVoice3-0.5B-2512/hift.pt" \
  --qwen-pretrain-path "${PATHOS_CKPT_ROOT}/Fun-CosyVoice3-0.5B-2512/CosyVoice-BlankEN" \
  --token-source lm_file \
  --lm-token-file "${PATHOS_CKPT_ROOT}/planner/lm_tokens_esd_test.json" \
  --run-dir outputs/eval_esd_test536_2x2
```

### 4.5 Run Probe-Independent SDHR (16 Affect–Descriptor Cells) and Quality Guardrails

```bash
# 16-cell Strict DSP Hit Rate (F0 mean, F0 std, F0 range, RMS range x 4 affects, Holm-corrected Wilcoxon)
python3 src/eval/eval_sdhr_16cells.py \
  --manifest outputs/eval_esd_test536_2x2/manifest.jsonl \
  --esd-root "${PATHOS_DATA_ROOT}/cv3_esd_pilot" \
  --out-file outputs/eval_esd_test536_2x2/sdhr_report.json

# Quality guardrails (WER / CER / SpkSim)
python3 src/eval/eval_quality_guardrails.py \
  --manifest outputs/eval_esd_test536_2x2/manifest.jsonl \
  --wav-dir outputs/eval_esd_test536_2x2/wavs \
  --out-dir outputs/eval_esd_test536_2x2/quality
```

---

## 5. Honesty and Reproducibility Boundaries

1. **Within-Synthesizer Causal Estimands**: Here "causal" refers strictly to controlled interventions $\mathrm{do}(H = H_e)$ and $\mathrm{do}(U = U_e)$ on the two native interfaces *inside the synthesizer* under fixed text, speaker reference, and decoding seed. It does not claim to identify the natural causal effect of human emotion from observational speech.
2. **Corpus Licensing**: Following the licenses of ESD, Emilia, EmotionTalk, and LibriSpeech, raw audio recordings are not redistributed in this repository. We provide the exact held-out pair manifests (`data_manifests/esd_test536_pairs.jsonl`, `data_manifests/emilia64_capacity_pairs.jsonl`), per-case sampling seeds, controlled vocabularies, and filtering scripts to reconstruct all splits deterministically from official corpus releases.
3. **Evaluation Integrity**: Every reported table entry uses the frozen 536-pair ESD test manifest, neutral-utterance-clustered paired bootstrap ($B = 2,000$ draws), and explicit speaker/intelligibility guardrails. Do not use this research artifact to impersonate individuals without consent.

---

## 6. Citation

```bibtex
@inproceedings{sun2027pathostts,
  title     = {{PATHOS-TTS}: Path-Specific Causal Emotion Editing through Instruction Planning and Native Acoustic Conditioning},
  author    = {Sun, Zixun and Ye, Ruisi and Huang, Zikai and Zhao, Zhou and Xu, Mingye},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence (AAAI)},
  year      = {2027}
}
```
