#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Export the peer-LM handoff manifest for the TN/TT cells of the P7 joint
LM x Flow 2x2 factorial.

We give the peer team, per evaluable ESD pair, ONLY the semantic content
(content sentence + target affect label). They render their OWN training-time
instruct template and let their CosyVoice3 LM plan the target-emotion speech
token from (text + affect) with NO access to the target recording. They return
one speech-token stream per case_id; our frozen harness then feeds those tokens
to the same P7 Flow and scores emotion2vec identically to NN/NT.

The case set is produced by importing ``load_cases`` from the evaluator with
``token_source="none"`` so the exported case_ids are exactly the set the
harness will evaluate in ``lm_file`` mode (neutral assets + target wav present).
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "eval"))
from eval_factorial_2x2 import load_cases, TARGETS  # noqa: E402

README = """# Handoff: peer-LM target-emotion speech tokens (P7 joint LM x Flow, {split} split)

## What you receive
`{jsonl_name}` — one JSON object per line, {n} cases, 4 affects {targets}:

```
{example}
```

Fields:
- `case_id`   : return key. **You MUST key your output by this exact string.**
- `text`      : content sentence to speak.
- `target_affect` : one of angry / happy / sad / surprise. Render it with YOUR
                 own training-time instruct template (we intentionally do not
                 impose ours, to stay in your LM's training distribution).
- `spk`       : ESD speaker id (for your reference / optional speaker prompt).
- `neutral_utt` / `target_utt` : provenance only; **do NOT read the target
                 recording** — the LM must plan the token from text+affect alone
                 (that is the deployable claim we are testing).
- `neutral_wav` : path to the neutral rendition of the same sentence, provided
                 ONLY if you want it as a speaker/style-neutral acoustic prompt.
                 Using the target recording in any way invalidates the cell.

## What you return
A single file `lm_tokens_esd_{split}.json` (or `.pt`):

```
{{ "<case_id>": [<int>, <int>, ...], ... }}
```

- Value = the **pure CosyVoice3 speech-token id stream (25 Hz)** that your LM
  would hand to Flow — i.e. the acoustic speech tokens only.
- **Strip** any sos / eos / task-id / text tokens. No special tokens.
- Same `speech_tokenizer_v3` codebook as the shared CosyVoice3 framework (ids
  are plain non-negative ints). Length is yours to decide (the LM plans
  duration/prosody — that is exactly the TN/TT variable).
- One entry per `case_id`. Missing case_ids are skipped by our harness (not
  fatal), but please aim for full coverage of all {n} cases.

## How we consume it (for your awareness; you do not run this)
```
python3 p7_eval_tn_tt.py --mode all --split {split} \\
    --token-source lm_file --lm-token-file lm_tokens_esd_{split}.json ...
```
Cells: NN/NT reuse the neutral token; **TN/TT use your token**; the Flow
embedding is always the neutral CAM++ anchor; emotion2vec + neutral-utterance-clustered
paired bootstrap are identical to the frozen NN->NT run.
"""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--esd-root", default="${PATHOS_DATA_ROOT}/cv3_esd_pilot")
    parser.add_argument("--split", default="dev", choices=("dev", "test"))
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--max-cases", type=int, default=0)
    args = parser.parse_args()

    cases, broken = load_cases(args.esd_root, args.split, args.max_cases, token_source="none")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_name = f"lm_input_esd_{args.split}.jsonl"
    jsonl_path = out_dir / jsonl_name

    rows = []
    with jsonl_path.open("w", encoding="utf-8") as handle:
        for case in cases:
            row = {
                "case_id": case["case_id"],
                "text": case["text"],
                "target_affect": case["target_affect"],
                "spk": case["speaker"],
                "neutral_utt": case["neutral_utt"],
                "target_utt": case["target_utt"],
                "neutral_wav": case["neutral_wav"],
            }
            rows.append(row)
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    counts = Counter(row["target_affect"] for row in rows)
    stats = {"split": args.split, "n_cases": len(rows), "class_counts": dict(counts), "skipped": broken, "jsonl": str(jsonl_path)}
    (out_dir / "export_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    example = json.dumps(rows[0], ensure_ascii=False, indent=2) if rows else "{}"
    (out_dir / "README_HANDOFF.md").write_text(
        README.format(split=args.split, jsonl_name=jsonl_name, n=len(rows), targets=list(TARGETS), example=example),
        encoding="utf-8",
    )
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    print(f"[export] wrote {jsonl_path}")
    print(f"[export] wrote {out_dir / 'README_HANDOFF.md'}")


if __name__ == "__main__":
    main()
