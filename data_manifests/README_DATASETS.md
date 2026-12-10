# Dataset Manifests & Preparation Guide (`data_manifests/`)

In compliance with the redistribution terms of third-party speech corpora, **PATHOS-TTS** does not bundle raw audio files (`.wav`/`.flac`). Instead, this directory provides:
1. Official download links and directory preparation instructions;
2. The exact frozen evaluation and capacity manifests (`esd_test536_pairs.jsonl` and `emilia64_capacity_pairs.jsonl`) with per-case sampling seeds and relative paths;
3. Complete filtering and gate statistics (`dataset_filtering_stats.json` and `emilia64_build_report.json`) matching the main paper and supplementary tables.

---

## 1. Official Corpus Sources

| Corpus | Role in PATHOS-TTS | Official Source / License |
|---|---|---|
| **ESD (Emotional Speech Dataset)** | Held-out evaluation benchmark (536 matched neutral–target pairs), planner supervision, and Stage-2 Flow readout adaptation | [HLTSingapore/Emotional-Speech-Data](https://github.com/HLTSingapore/Emotional-Speech-Data) |
| **Emilia (`ZH-B000001`, `ZH-B000002`, `ZH-B000004`)** | Unlabeled general-domain speech pool for five-field weak supervision and Stage-C synthetic neutral–target pair construction | [amphionspace/Emilia-Dataset](https://huggingface.co/datasets/amphionspace/Emilia-Dataset) |
| **LibriSpeech (`test-clean`)** | Cross-speaker speaker-similarity listening evaluation (20 unseen speaker prompts) | [OpenSLR SLR12](https://www.openslr.org/12) |

---

## 2. Expected Local Directory Layout

Set `export PATHOS_DATA_ROOT=/path/to/datasets` and organize your extracted ESD split as follows:

```text
${PATHOS_DATA_ROOT}/cv3_esd_pilot/
├── wavs/
│   ├── train/
│   ├── dev/
│   └── test/
│       ├── esd_0010_Neutral_0010_000002_000.wav
│       ├── esd_0010_Angry_0010_000352_000.wav
│       └── ...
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
    ├── esd_delta_pairs_train.tsv   # 7,424 matched neutral-to-target pairs
    ├── esd_delta_pairs_dev.tsv     # 990 matched neutral-to-target pairs (389 neutral clusters)
    └── esd_delta_pairs_test.tsv    # 536 matched neutral-to-target pairs (held-out speakers)
```

---

## 3. Manifest Files in This Directory

### 3.1 `esd_test536_pairs.jsonl` (Held-Out Main Benchmark)
- **Count**: $536$ matched neutral–target pairs across $4$ target affects (`angry`: 147, `happy`: 110, `sad`: 176, `surprise`: 103) from speaker-disjoint ESD test partitions.
- **Fields per line**:
  - `case_id`: Unique paired intervention key `<neutral_utt>__to__<target_utt>`.
  - `neutral_utt`: Source neutral utterance ID (provides reference identity $U_N$ and unadapted token plan $H_{\mathrm{un}}$).
  - `target_utt`: Matched ground-truth target utterance ID (same speaker and text; used **only** as an evaluation reference, never as a synthesis input).
  - `speaker`: ESD speaker ID (`0010`, `0019`).
  - `text`: Shared utterance transcript.
  - `target_affect`: Requested target emotion (`angry`, `happy`, `sad`, `surprise`).
  - `e2v_class_id`: Canonical class index consumed by `SpkEmotionWarp` (`happy: 1, sad: 2, angry: 3, surprise: 4`).
  - `neutral_wav_rel` / `target_wav_rel`: Relative path under `${PATHOS_DATA_ROOT}/cv3_esd_pilot/`.
  - `seed`: Frozen per-case deterministic sampling seed (`20260717 + 1009 * case_index`).

### 3.2 `emilia64_capacity_pairs.jsonl` & `emilia64_build_report.json`
- **Count**: $64$ balanced synthetic neutral–target pairs ($16$ per affect across `angry`, `happy`, `sad`, `surprised`) with `emotion2vec` top probability $\ge 0.70$ (range $[0.7007, 0.9999]$, mean $0.9141$, seed `20260722`).
- Used for the source-domain mechanism-capacity control in Supplementary Section 7.6.

### 3.3 `dataset_filtering_stats.json`
- Records exact pair counts, session counts, gate thresholds, and probe calibration ceilings reported across the main paper and supplementary tables.
