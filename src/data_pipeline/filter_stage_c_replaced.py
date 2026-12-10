#!/usr/bin/env python3
"""p8_filter_replaced.py — P8 Step 0: 从 Stage-C selected.jsonl 过滤 replaced=true 样本。

只保留 CV3 合成"效果好"的样本（e2v 打分 synth 更符合目标情感 -> replaced=true）。
每条输出:
  utt / text / clip_path(emilia原音3s,音色prompt) / synth_path(target情感synth)
  target_e2v_label / target_affect_zh / target_affect_en / target_instruct
  orig_target_prob / synth_target_prob / delta_target_prob

target_affect_zh: replaced.jsonl 里为 None, 从 target_instruct 的"心理状态：XXX"抠出。

用法:
  python3 p8_filter_replaced.py \
    --stage-c-dir ${PATHOS_DATA_ROOT}/stage_c_raw \
    --out ${PATHOS_DATA_ROOT}/stage_c/p8_replaced.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path

# 心理状态：XXX（；| ，| <|endofprompt| 结尾）
_AFFECT_RE = re.compile(r"心理状态：([^；，<]+)")

# affect_zh -> affect_en（与 stage_c_build_instruct.AFFECT_ZH 反向对齐）
AFFECT_ZH2EN = {
    "开心愉快": "happy", "生气愤怒": "angry", "伤心低落": "sad",
    "惊讶兴奋": "surprised", "平静自然": "neutral",
    "恐惧不安": "fearful", "厌恶反感": "disgusted",
}


def parse_affect_zh(target_instruct: str) -> str:
    if not target_instruct:
        return ""
    m = _AFFECT_RE.search(target_instruct)
    return m.group(1).strip() if m else ""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage-c-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-delta", type=float, default=0.0,
                    help="只保留 delta_target_prob >= 此阈值的（默认0=全部replaced）")
    args = ap.parse_args()

    sc_dir = Path(args.stage_c_dir)
    # 优先用 replaced.jsonl（已是 replaced 子集），否则从 selected.jsonl 过滤
    repl = sc_dir / "replaced.jsonl"
    sel = sc_dir / "selected.jsonl"
    src = repl if repl.exists() else sel
    print(f"[filter] source = {src}", flush=True)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    n_in = n_out = n_skip_notrepl = n_skip_nofile = n_skip_affect = n_skip_delta = 0
    fout = out_path.open("w", encoding="utf-8")
    with src.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                d = json.loads(line)
            except Exception:
                continue
            n_in += 1
            # 只要 replaced=true
            if not d.get("replaced", False) and d.get("decision") != "replaced":
                n_skip_notrepl += 1
                continue
            delta = float(d.get("delta_target_prob", 0.0) or 0.0)
            if delta < args.min_delta:
                n_skip_delta += 1
                continue
            clip_path = d.get("clip_path", "")
            synth_path = d.get("synth_path", "")
            if not clip_path or not os.path.exists(clip_path):
                n_skip_nofile += 1
                continue
            if not synth_path or not os.path.exists(synth_path):
                n_skip_nofile += 1
                continue
            affect_zh = parse_affect_zh(d.get("target_instruct", ""))
            if not affect_zh:
                n_skip_affect += 1
                continue
            affect_en = AFFECT_ZH2EN.get(affect_zh, d.get("target_affect_en", ""))
            rec = {
                "utt": d["utt"],
                "text": d.get("text", ""),
                "clip_path": clip_path,          # emilia 原音3s = 音色 prompt（两次合成共用）
                "target_synth_path": synth_path,  # Stage-C 已合成的 target 情感版
                "sidecar_path": d.get("sidecar_path", ""),
                "target_e2v_label": d.get("target_e2v_label", ""),
                "target_affect_en": affect_en,
                "target_affect_zh": affect_zh,
                "target_instruct": d.get("target_instruct", ""),
                "orig_target_prob": d.get("orig_target_prob"),
                "synth_target_prob": d.get("synth_target_prob"),
                "delta_target_prob": delta,
            }
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n_out += 1
    fout.close()

    report = {
        "source": str(src),
        "n_in": n_in, "n_out": n_out,
        "n_skip_not_replaced": n_skip_notrepl,
        "n_skip_missing_file": n_skip_nofile,
        "n_skip_no_affect": n_skip_affect,
        "n_skip_below_delta": n_skip_delta,
        "min_delta": args.min_delta,
        "out": str(out_path),
    }
    rep_path = out_path.with_suffix(".filter_report.json")
    rep_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[filter] DONE {json.dumps(report, ensure_ascii=False)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
