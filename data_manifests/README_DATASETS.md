# Dataset Manifests & Preparation Guide (`data_manifests/`)

This guide lists official corpus sources, explains how to prepare local inputs, and describes the evaluation protocol. Obtain the source audio from the original providers under their access terms.

---

## 1. Official Corpus Sources

| Corpus | Role in PATHOS-TTS | Official Source / License |
|---|---|---|
| **ESD (Emotional Speech Dataset)** | Sampled subsets for training and held-out evaluation | [Official access and license](https://github.com/HLTSingapore/Emotional-Speech-Data#license) |
| **Emilia (`ZH-B000001`, `ZH-B000002`, `ZH-B000004`)** | Unlabeled general-domain speech pool for five-field weak supervision and Stage-C synthetic neutral–target pair construction | [amphionspace/Emilia-Dataset](https://huggingface.co/datasets/amphionspace/Emilia-Dataset) |
| **LibriSpeech (`test-clean`)** | Cross-speaker speaker-similarity listening evaluation (20 unseen speaker prompts) | [OpenSLR SLR12](https://www.openslr.org/12) |

For ESD, follow the provider’s access procedure and the citation and acknowledgment requirements in the dataset license. The [official repository](https://github.com/HLTSingapore/Emotional-Speech-Data) provides the license form and recommended references.

---

## 2. Expected Local Directory Layout

After obtaining ESD through its official access procedure, set `export PATHOS_DATA_ROOT=/path/to/datasets` and organize your locally prepared inputs as follows:

```text
${PATHOS_DATA_ROOT}/cv3_esd_pilot/
├── wavs/
│   ├── train/
│   ├── dev/
│   └── test/
├── data_dir/
│   ├── train/
│   ├── dev/
│   └── test/
│       ├── wav.scp
│       ├── text
│       ├── utt2spk
│       ├── utt2embedding.pt        # 192-d CAM++ embeddings (extracted via campplus.onnx)
│       └── utt2speech_token.pt     # 25 Hz CosyVoice3 speech tokens (speech_tokenizer_v3.batch.onnx)
└── delta_pairs/
    ├── esd_delta_pairs_train.tsv
    ├── esd_delta_pairs_dev.tsv
    └── esd_delta_pairs_test.tsv
```

For evaluation, sample from a held-out partition and match neutral and target-emotion recordings by speaker and text. Use the same pairs, neutral references, and case-level seeds across all conditions. Use the target recording only as an evaluation reference, not as a synthesis input. See the [reproducibility protocol](../REPRODUCIBILITY.md) for the evaluation steps.

---

## 3. Capacity Manifest and Aggregate Reports

### 3.1 `emilia64_capacity_pairs.jsonl` & `emilia64_build_report.json`
- **Count**: $64$ balanced synthetic neutral–target pairs ($16$ per affect across `angry`, `happy`, `sad`, `surprised`) with `emotion2vec` top probability $\ge 0.70$ (range $[0.7007, 0.9999]$, mean $0.9141$, seed `20260722`).
- Used for the source-domain mechanism-capacity control in Supplementary Section 7.6.

### 3.2 `dataset_filtering_stats.json`
- Records aggregate filtering counts, gate thresholds, and probe calibration results.
