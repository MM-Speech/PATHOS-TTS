#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Strict DSP Hit Rate (SDHR) Evaluator over 16 Affect-Descriptor Cells.

Implements Section 5.1 ("Probe-Independent Acoustic Alignment") and
Supplementary Section 9.3 ("SDHR Descriptor Selection and Computation"):
  - Converts waveforms to mono at 24 kHz using librosa.
  - Frame length = 1,024 samples, hop length = 256 samples.
  - F0 extracted in [60, 600] Hz (unvoiced frames excluded):
      * f0_mean  : arithmetic mean of voiced F0 frames
      * f0_std   : population standard deviation (ddof=0) of voiced F0 frames
      * f0_range : P95 - P5 of voiced F0 frames
  - RMS extracted in linear-amplitude domain:
      * rms_range: P95 - P5 of frame-level RMS energy
  - Reference directions fixed on real ESD before evaluating synthesized speech:
      * angry, happy, surprise : +1 for all 4 descriptors
      * sad                    : +1 for (f0_mean, rms_range), -1 for (f0_std, f0_range)
  - Each of the 16 affect x descriptor cells is tested with a one-sided paired
    Wilcoxon signed-rank test, and the 16 p-values are jointly adjusted with the
    Holm step-down procedure. A cell is a strict hit iff its median displacement
    matches d_{e,k} and its Holm-adjusted p-value < 0.05.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.stats import wilcoxon

AFFECTS = ("angry", "happy", "sad", "surprise")
DESCRIPTORS = ("f0_mean", "f0_std", "f0_range", "rms_range")

# Pre-specified reference directions d_{e,k} from paired real ESD speech (Suppl. Sec. 9.3)
REFERENCE_DIRECTIONS: Dict[str, Dict[str, int]] = {
    "angry": {"f0_mean": +1, "f0_std": +1, "f0_range": +1, "rms_range": +1},
    "happy": {"f0_mean": +1, "f0_std": +1, "f0_range": +1, "rms_range": +1},
    "surprise": {"f0_mean": +1, "f0_std": +1, "f0_range": +1, "rms_range": +1},
    "sad": {"f0_mean": +1, "f0_std": -1, "f0_range": -1, "rms_range": +1},
}


def extract_four_descriptors(
    wav_path: str,
    sr_target: int = 24000,
    frame_length: int = 1024,
    hop_length: int = 256,
    fmin: float = 60.0,
    fmax: float = 600.0,
) -> Optional[Dict[str, float]]:
    """Extract (f0_mean, f0_std, f0_range, rms_range) per Supplementary Section 9.3."""
    import librosa

    y, _ = librosa.load(wav_path, sr=sr_target, mono=True)
    if y.size < frame_length:
        return None

    rms = librosa.feature.rms(y=y, frame_length=frame_length, hop_length=hop_length)[0]
    if rms.size == 0:
        return None
    rms_range = float(np.percentile(rms, 95) - np.percentile(rms, 5))

    f0, _, _ = librosa.pyin(
        y,
        fmin=fmin,
        fmax=fmax,
        sr=sr_target,
        frame_length=frame_length,
        hop_length=hop_length,
    )
    voiced = f0[~np.isnan(f0)]
    if voiced.size < 3:
        return None

    return {
        "f0_mean": float(np.mean(voiced)),
        "f0_std": float(np.std(voiced, ddof=0)),
        "f0_range": float(np.percentile(voiced, 95) - np.percentile(voiced, 5)),
        "rms_range": rms_range,
    }


def holm_adjust(p_values: List[float]) -> List[float]:
    """Holm step-down multiple-testing adjustment over m hypotheses."""
    m = len(p_values)
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    adjusted = [1.0] * m
    running_max = 0.0
    for rank, (orig_idx, pval) in enumerate(indexed):
        scaled = min(1.0, float(pval) * (m - rank))
        running_max = max(running_max, scaled)
        adjusted[orig_idx] = running_max
    return adjusted


def evaluate_sdhr_16cells(
    paired_displacements: Dict[Tuple[str, str], List[float]],
    alpha: float = 0.05,
) -> Dict[str, object]:
    """Evaluate all 16 (affect, descriptor) cells with one-sided Wilcoxon + Holm."""
    cell_keys: List[Tuple[str, str]] = [
        (aff, desc) for aff in AFFECTS for desc in DESCRIPTORS
    ]
    raw_pvals: List[float] = []
    medians: List[float] = []
    ref_dirs: List[int] = []
    counts: List[int] = []

    for aff, desc in cell_keys:
        deltas = np.asarray(paired_displacements.get((aff, desc), []), dtype=np.float64)
        deltas = deltas[~np.isnan(deltas)]
        d_ref = REFERENCE_DIRECTIONS[aff][desc]
        ref_dirs.append(d_ref)
        counts.append(int(deltas.size))
        if deltas.size == 0 or np.all(deltas == 0):
            medians.append(float("nan"))
            raw_pvals.append(1.0)
            continue

        med = float(np.median(deltas))
        medians.append(med)
        alt = "greater" if d_ref > 0 else "less"
        try:
            res = wilcoxon(deltas, alternative=alt, zero_method="wilcox")
            raw_pvals.append(float(res.pvalue))
        except Exception:
            raw_pvals.append(1.0)

    adj_pvals = holm_adjust(raw_pvals)
    cells_out = {}
    hits = 0
    for idx, (aff, desc) in enumerate(cell_keys):
        med = medians[idx]
        d_ref = ref_dirs[idx]
        dir_ok = (not np.isnan(med)) and ((med > 0 and d_ref > 0) or (med < 0 and d_ref < 0))
        strict_hit = bool(dir_ok and adj_pvals[idx] < alpha)
        if strict_hit:
            hits += 1
        cells_out[f"{aff}__{desc}"] = {
            "affect": aff,
            "descriptor": desc,
            "n_pairs": counts[idx],
            "reference_direction": d_ref,
            "median_displacement": med,
            "direction_match": bool(dir_ok),
            "p_raw_one_sided": raw_pvals[idx],
            "p_holm_adjusted": adj_pvals[idx],
            "strict_hit": strict_hit,
        }

    return {
        "n_cells": 16,
        "strict_hits": hits,
        "SDHR": hits / 16.0,
        "SDHR_fraction": f"{hits}/16",
        "alpha": alpha,
        "cells": cells_out,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Compute 16-cell Strict DSP Hit Rate (SDHR).")
    ap.add_argument("--manifest", required=True, help="JSONL manifest with target and neutral wav paths per case.")
    ap.add_argument("--target-key", default="tt_wav", help="JSON key for synthesized target-affect wav (e.g. tt_wav, nt_wav, tn_wav, after_wav).")
    ap.add_argument("--neutral-key", default="nn_wav", help="JSON key for paired neutral wav (e.g. nn_wav, before_wav).")
    ap.add_argument("--out-file", required=True, help="Output JSON report path.")
    args = ap.parse_args()

    rows = [
        json.loads(line)
        for line in Path(args.manifest).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    displacements: Dict[Tuple[str, str], List[float]] = defaultdict(list)
    cache: Dict[str, Optional[Dict[str, float]]] = {}

    def _get_feat(path: str) -> Optional[Dict[str, float]]:
        if path not in cache:
            cache[path] = extract_four_descriptors(path)
        return cache[path]

    for idx, row in enumerate(rows, 1):
        aff = str(row.get("target_affect", "")).strip().lower()
        if aff == "surprised":
            aff = "surprise"
        if aff not in AFFECTS:
            continue
        tgt_wav = row.get(args.target_key) or row.get("after_wav")
        neu_wav = row.get(args.neutral_key) or row.get("before_wav")
        if not tgt_wav or not neu_wav:
            continue
        f_tgt = _get_feat(tgt_wav)
        f_neu = _get_feat(neu_wav)
        if f_tgt is None or f_neu is None:
            continue
        for desc in DESCRIPTORS:
            displacements[(aff, desc)].append(f_tgt[desc] - f_neu[desc])
        if idx % 50 == 0:
            print(f"[sdhr] processed {idx}/{len(rows)} pairs", flush=True)

    report = evaluate_sdhr_16cells(displacements)
    out_path = Path(args.out_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[sdhr] DONE: {report['SDHR_fraction']} ({report['SDHR']:.4f}) -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
