#!/usr/bin/env python3
"""Stage5 v2: export cv_zs sidecar to CosyVoice3 training format.

Key differences from stage5_export_cosyvoice.py:
1) `instruct` is CV3-wrapped natural instruction:
   "You are a helpful assistant. 请根据以下要求表达这句话：...<|endofprompt|>"
2) Keeps structured sidecar fields as per-utt TSV files for diagnostics/sampling.
3) Avoids copying target text into instruction by default; focus span is optional and short.

Stdlib-only: can run on B launcher pods.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional, Tuple

END_PROMPT = "<|endofprompt|>"
CV3_PREFIX = "You are a helpful assistant. 请根据以下要求表达这句话："
UNKNOWN = "unknown"


def clean_text(s: Any) -> str:
    return " ".join(str(s or "").replace("\t", " ").replace("\r", " ").split())


def sidecar_path(sidecar_dir: Path, stem: str) -> Path:
    bucket = stem[:2] if len(stem) >= 2 else stem
    return sidecar_dir / bucket / f"{stem}.causal.json"


def load_json(path: Path) -> Tuple[Optional[Dict[str, Any]], str]:
    try:
        with path.open("r", encoding="utf-8") as f:
            return json.load(f), ""
    except Exception as e:
        return None, str(e)


def zh_affect(x: str) -> str:
    mp = {
        "neutral": "平静自然", "happy": "开心愉快", "angry": "生气愤怒", "sad": "伤心低落",
        "fearful": "害怕紧张", "surprised": "惊讶", "anxious": "焦虑不安", "excited": "兴奋激动",
        "frustrated": "挫败烦躁", "disappointed": "失望", "calm": "冷静沉稳", "unknown": "自然",
    }
    return mp.get(str(x or UNKNOWN), str(x or UNKNOWN))


def zh_speech_act(x: str) -> str:
    mp = {
        "statement": "陈述", "question": "提问", "request": "请求", "command": "命令",
        "agreement": "赞同", "disagreement": "反对", "praise": "称赞", "criticism": "批评",
        "complaint": "抱怨", "apology": "道歉", "comfort": "安慰", "joke": "玩笑",
        "threat": "威胁", "unknown": "自然表达",
        # 2026-07-04 补齐 prompt 枚举缺失键（原缺失时会英文泄漏进 instruct）
        "warning": "警告", "refusal": "拒绝", "thanks": "感谢", "suggestion": "建议",
        "greeting": "打招呼", "farewell": "告别", "comforting": "安慰",
        "teasing": "调侃", "threatening": "威胁",
    }
    return mp.get(str(x or UNKNOWN), str(x or UNKNOWN))


def zh_domain(x: str) -> str:
    mp = {
        "workplace": "工作或商业场景", "family": "家庭场景", "school": "校园场景",
        "service": "服务沟通场景", "medical": "医疗场景", "public": "公共场合",
        "online": "线上交流", "social": "社交场景", "fantasy": "虚构叙事场景",
        "conflict": "冲突场景", "unknown": "日常语境",
    }
    return mp.get(str(x or UNKNOWN), str(x or UNKNOWN))


def prominence_text(x: str) -> str:
    mp = {
        "none": "自然重音", "weak": "轻微强调", "strong": "明显强调",
        "contrastive": "对比性强调", "unknown": "自然重音",
    }
    return mp.get(str(x or UNKNOWN), str(x or UNKNOWN))


def zh_pragmatic(x: str) -> str:
    mp = {
        "literal": "直白", "ironic": "反语", "sarcastic": "讽刺", "rhetorical": "修辞",
        "emphatic": "强调", "joking": "玩笑", "teasing": "调侃",
        "understatement": "轻描淡写", "overstatement": "夸张",
        "polite": "礼貌", "impolite": "不礼貌", "unknown": "",
    }
    return mp.get(str(x or UNKNOWN), str(x or UNKNOWN))


def nested_value(sc: Mapping[str, Any], group: str, key: str, default: str = UNKNOWN) -> str:
    obj = sc.get(group) or {}
    if isinstance(obj, Mapping):
        v = obj.get(key)
        if isinstance(v, Mapping):
            return str(v.get("value", default) or default)
        if v not in (None, ""):
            return str(v)
    return default


def nested_conf(sc: Mapping[str, Any], group: str, key: str) -> Optional[float]:
    obj = sc.get(group) or {}
    if isinstance(obj, Mapping):
        v = obj.get(key)
        if isinstance(v, Mapping):
            try:
                return float(v.get("confidence"))
            except Exception:
                return None
    return None


def sidecar_field(sc: Mapping[str, Any], flat_key: str, nested_group: str = "", nested_key: str = "", default: str = UNKNOWN) -> str:
    v = sc.get(flat_key)
    if v not in (None, ""):
        return str(v)
    if nested_group and nested_key:
        return nested_value(sc, nested_group, nested_key, default)
    return default


def vad_arousal(sc: Mapping[str, Any]) -> str:
    vad = sc.get("vad") or {}
    if isinstance(vad, Mapping) and vad.get("arousal") not in (None, ""):
        return str(vad.get("arousal"))
    # Compact causal sidecar may store arousal proxy as acoustics.energy confidence/value.
    return ""


def confidence(sc: Mapping[str, Any]) -> str:
    for k in ("confidence", "overall_confidence"):
        if sc.get(k) not in (None, ""):
            return str(sc.get(k))
    vals = []
    for group in ("context", "speaker_function", "prosody", "acoustics", "listener_interpretation"):
        obj = sc.get(group) or {}
        if isinstance(obj, Mapping):
            for v in obj.values():
                if isinstance(v, Mapping) and v.get("confidence") is not None:
                    try:
                        vals.append(float(v.get("confidence")))
                    except Exception:
                        pass
    return f"{sum(vals)/len(vals):.3f}" if vals else ""


def extract_fields(sc: Mapping[str, Any]) -> Dict[str, str]:
    affect = sidecar_field(sc, "affect", "speaker_function", "emotion")
    speech_act = sidecar_field(sc, "speech_act", "speaker_function", "speech_act")
    scene_domain = sidecar_field(sc, "scene_domain", "context", "scene")
    stance = sidecar_field(sc, "stance", "speaker_function", "stance")
    politeness = sidecar_field(sc, "politeness")
    pragmatic_mode = sidecar_field(sc, "pragmatic_mode", "speaker_function", "pragmatic_mode")
    interaction_valence = sidecar_field(sc, "interaction_valence", "context", "interaction")
    prominence = sidecar_field(sc, "prominence", "prosody", "prominence")
    focus_span = clean_text(sc.get("focus_span") or "")
    if not focus_span:
        focus_span = clean_text(nested_value(sc, "prosody", "focus_span", ""))
    return {
        "affect": affect,
        "affect_zh": zh_affect(affect),
        "speech_act": speech_act,
        "speech_act_zh": zh_speech_act(speech_act),
        "scene_domain": scene_domain,
        "scene_domain_zh": zh_domain(scene_domain),
        "stance": stance,
        "politeness": politeness,
        "pragmatic_mode": pragmatic_mode,
        "pragmatic_mode_zh": zh_pragmatic(pragmatic_mode),
        "interaction_valence": interaction_valence,
        "prominence": prominence,
        "prominence_zh": prominence_text(prominence),
        "focus_span": focus_span,
        "confidence": confidence(sc),
        "vad_arousal": vad_arousal(sc),
        "source": str(sc.get("source", "")),
        "schema_version": str(sc.get("schema_version", "")),
    }


def arousal_text(x: str) -> str:
    try:
        a = float(x)
        if a >= 0.45:
            return "，情绪能量较高"
        if a <= -0.35:
            return "，语气较克制"
    except Exception:
        pass
    return ""


def build_core_instruction(fields: Mapping[str, str], *, include_focus: bool, max_focus_chars: int) -> str:
    parts = [
        f"场景：{fields['scene_domain_zh']}",
        f"心理状态：{fields['affect_zh']}{arousal_text(fields.get('vad_arousal', ''))}",
        f"言语行为：{fields['speech_act_zh']}",
    ]
    tone_bits = []
    prom = fields.get("prominence_zh", "")
    prag_raw = fields.get("pragmatic_mode", "")
    prag_zh = fields.get("pragmatic_mode_zh", "") or prag_raw
    if prom and prom != "自然重音":
        tone_bits.append(prom)
    if prag_raw and prag_raw != UNKNOWN:
        tone_bits.append(f"语用方式{prag_zh}")
    if tone_bits:
        parts.append("语气要求：" + "，".join(tone_bits))
    focus = clean_text(fields.get("focus_span", ""))
    if include_focus and focus and len(focus) <= max_focus_chars:
        parts.append(f"重音焦点：{focus}")
    return "；".join(parts)


def build_cv3_instruction(core: str, max_chars: int) -> str:
    """CosyVoice3 native instruct wrapper."""
    core = clean_text(core)
    s = CV3_PREFIX + core
    if len(s) > max_chars:
        s = s[:max_chars].rstrip("；,，。 ")
    return s + END_PROMPT


def build_plain_instruction(core: str, max_chars: int) -> str:
    """TTS-agnostic canonical natural-language instruction."""
    core = clean_text(core)
    s = f"请按照以下表达要求朗读：{core}"
    if len(s) > max_chars:
        s = s[:max_chars].rstrip("；,，。 ")
    return s + END_PROMPT


def select_train_instruction(wrapper: str, core: str, max_chars: int) -> str:
    if wrapper == "cv3":
        return build_cv3_instruction(core, max_chars)
    if wrapper == "plain":
        return build_plain_instruction(core, max_chars)
    if wrapper == "raw":
        s = clean_text(core)
        if len(s) > max_chars:
            s = s[:max_chars].rstrip("；,，。 ")
        return s + END_PROMPT
    raise ValueError(f"unknown train_wrapper: {wrapper}")


def raw_instruction(sc: Mapping[str, Any], fields: Mapping[str, str]) -> str:
    s = clean_text(sc.get("instruction_text") or "")
    if s:
        return s if s.endswith(END_PROMPT) else s + END_PROMPT
    # Conservative raw fallback, not used as train `instruct` in v2.
    core = "；".join([
        f"场景：{fields['scene_domain_zh']}",
        f"心理状态：{fields['affect_zh']}",
        f"言语行为：{fields['speech_act_zh']}",
    ])
    return core + END_PROMPT


def speaker_id(audio_path: str, mode: str, fixed: str) -> str:
    if mode == "fixed":
        return fixed
    if mode == "emilia_by_path":
        return "emilia_zh" if "emilia_zh" in audio_path.lower() else "unknown"
    h = hashlib.md5(audio_path.encode("utf-8")).hexdigest()[:8]
    return f"spk_{h}"


def iter_manifest(path: Path, start: int = 0) -> Iterable[Tuple[int, str, str]]:
    with path.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if idx < start:
                continue
            line = line.rstrip("\n")
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t")
            if len(parts) < 2:
                continue
            yield idx, parts[0], parts[1]


def open_outputs(out_dir: Path, names):
    out_dir.mkdir(parents=True, exist_ok=True)
    handles = {}
    tmps = {}
    for name in names:
        final = out_dir / name
        tmp = out_dir / f"{name}.tmp.{os.getpid()}"
        tmps[name] = (tmp, final)
        handles[name] = tmp.open("w", encoding="utf-8")
    return handles, tmps


def close_commit(handles, tmps):
    for fh in handles.values():
        fh.close()
    for name, (tmp, final) in tmps.items():
        os.replace(tmp, final)


def export_one_chunk(
    manifest: "Path | str",
    sidecar_dir: "Path | str",
    out_dir: "Path | str",
    *,
    utt_prefix: str = "cv3w",
    start: int = 0,
    limit: int = 0,
    speaker_mode: str = "emilia_by_path",
    fixed_spk: str = "emilia_zh",
    max_text_chars: int = 500,
    max_instr_chars: int = 240,
    include_focus: bool = False,
    max_focus_chars: int = 16,
    include_error: bool = False,
    train_wrapper: str = "cv3",
) -> Dict[str, Any]:
    """Export one manifest chunk → out_dir (wav.scp/text/instruct/... + build_report.json).

    Idempotent contract for the streaming launcher:
      * Caller MUST `os.makedirs(out_dir, exist_ok=False)` to claim ownership.
      * `build_report.json` is written atomically via tmp-rename at the very end.
      * Workers see `out_dir` exists but no build_report → in-progress / stale → skip.
      * Workers see `out_dir/build_report.json` exists → done → skip.
    """
    manifest = Path(manifest)
    sidecar_dir = Path(sidecar_dir)
    out_dir = Path(out_dir)
    file_names = [
        "wav.scp", "text", "utt2spk", "spk2utt", "instruct", "manifest.jsonl",
        "instruct_base", "instruct_cv3", "instruct_plain", "instruct_core", "instruct_raw", "train_wrapper", "scene_domain", "scene_domain_zh",
        "affect", "affect_zh", "speech_act", "speech_act_zh", "stance", "politeness",
        "pragmatic_mode", "interaction_valence", "prominence", "prominence_zh",
        "focus_span", "confidence", "vad_arousal", "sidecar_path", "source", "schema_version",
    ]
    handles, tmps = open_outputs(out_dir, file_names)
    report = {
        "version": "stage5_cv3wrapped_v2",
        "instruction_format": "cv3_wrapped_no_text_copy",
        "manifest": str(manifest),
        "sidecar_dir": str(sidecar_dir),
        "out_dir": str(out_dir),
        "n_seen": 0, "n_kept": 0, "n_missing_sidecar": 0, "n_error_sidecar": 0,
        "n_bad_json": 0, "n_text_too_long": 0, "speakers": {}, "started_at": int(time.time()),
        "include_focus": bool(include_focus), "max_focus_chars": max_focus_chars,
        "train_wrapper": train_wrapper,
    }
    spk_first: Dict[str, bool] = {}
    try:
        for row_idx, audio_path, text_raw in iter_manifest(manifest, start):
            if limit and report["n_seen"] >= limit:
                break
            report["n_seen"] += 1
            text = clean_text(text_raw)
            if len(text) > max_text_chars:
                report["n_text_too_long"] += 1
                continue
            stem = Path(audio_path).stem
            sc_path = sidecar_path(sidecar_dir, stem)
            if not sc_path.is_file():
                report["n_missing_sidecar"] += 1
                continue
            sc, err = load_json(sc_path)
            if sc is None:
                report["n_bad_json"] += 1
                continue
            if (not include_error) and sc.get("error"):
                report["n_error_sidecar"] += 1
                continue
            fields = extract_fields(sc)
            core = build_core_instruction(fields, include_focus=include_focus, max_focus_chars=max_focus_chars)
            instruct_base = core + END_PROMPT
            instruct_cv3 = build_cv3_instruction(core, max_instr_chars)
            instruct_plain = build_plain_instruction(core, max_instr_chars)
            instruct = select_train_instruction(train_wrapper, core, max_instr_chars)
            raw = raw_instruction(sc, fields)
            spk = speaker_id(audio_path, speaker_mode, fixed_spk)
            utt_id = f"{utt_prefix}_{report['n_kept']:08d}"

            handles["wav.scp"].write(f"{utt_id} {audio_path}\n")
            handles["text"].write(f"{utt_id} {text}\n")
            handles["utt2spk"].write(f"{utt_id} {spk}\n")
            handles["instruct"].write(f"{utt_id} {instruct}\n")
            handles["instruct_base"].write(f"{utt_id} {instruct_base}\n")
            handles["instruct_cv3"].write(f"{utt_id} {instruct_cv3}\n")
            handles["instruct_plain"].write(f"{utt_id} {instruct_plain}\n")
            handles["instruct_core"].write(f"{utt_id} {core}\n")
            handles["instruct_raw"].write(f"{utt_id} {raw}\n")
            handles["train_wrapper"].write(f"{utt_id} {train_wrapper}\n")
            handles["sidecar_path"].write(f"{utt_id} {sc_path}\n")
            for name in [
                "scene_domain", "scene_domain_zh", "affect", "affect_zh", "speech_act", "speech_act_zh",
                "stance", "politeness", "pragmatic_mode", "interaction_valence", "prominence", "prominence_zh",
                "focus_span", "confidence", "vad_arousal", "source", "schema_version",
            ]:
                handles[name].write(f"{utt_id} {clean_text(fields.get(name, ''))}\n")

            rec = {
                "utt_id": utt_id, "row_idx": row_idx, "audio_path": audio_path, "text": text,
                "spk": spk, "instruct": instruct, "instruct_core": core, "instruct_raw": raw,
                "sidecar_path": str(sc_path), "text_chars": len(text), "instr_chars": len(instruct), **fields,
            }
            handles["manifest.jsonl"].write(json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n")

            if spk not in spk_first:
                if spk_first:
                    handles["spk2utt"].write("\n")
                handles["spk2utt"].write(spk)
                spk_first[spk] = True
            handles["spk2utt"].write(f" {utt_id}")
            report["n_kept"] += 1
            report["speakers"][spk] = int(report["speakers"].get(spk, 0)) + 1
            if report["n_seen"] % 100000 == 0:
                print(f"[stage5-v2] seen={report['n_seen']} kept={report['n_kept']} missing={report['n_missing_sidecar']}", flush=True)
        handles["spk2utt"].write("\n")
        close_commit(handles, tmps)
        handles = {}
        report["finished_at"] = int(time.time())
        report["elapsed_sec"] = report["finished_at"] - report["started_at"]
        report["output_files"] = {name: str(out_dir / name) for name in file_names}
        # write build_report.json LAST so its presence is the canonical "done" marker
        report_tmp = out_dir / f"build_report.json.tmp.{os.getpid()}"
        report_tmp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(report_tmp, out_dir / "build_report.json")
        return report
    finally:
        for fh in handles.values():
            try:
                fh.close()
            except Exception:
                pass
        for tmp, _ in tmps.values():
            try:
                if tmp.exists():
                    tmp.unlink()
            except Exception:
                pass


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--sidecar_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--utt_prefix", default="cv3w")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--speaker_mode", choices=["emilia_by_path", "fixed", "hash"], default="emilia_by_path")
    ap.add_argument("--fixed_spk", default="emilia_zh")
    ap.add_argument("--max_text_chars", type=int, default=500)
    ap.add_argument("--max_instr_chars", type=int, default=240)
    ap.add_argument("--include_focus", action="store_true", help="include short focus_span in train instruction")
    ap.add_argument("--max_focus_chars", type=int, default=16)
    ap.add_argument("--include_error", action="store_true")
    ap.add_argument("--train_wrapper", choices=["cv3", "plain", "raw"], default="cv3")
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report = export_one_chunk(
        manifest=args.manifest,
        sidecar_dir=args.sidecar_dir,
        out_dir=out_dir,
        utt_prefix=args.utt_prefix,
        start=args.start,
        limit=args.limit,
        speaker_mode=args.speaker_mode,
        fixed_spk=args.fixed_spk,
        max_text_chars=args.max_text_chars,
        max_instr_chars=args.max_instr_chars,
        include_focus=args.include_focus,
        max_focus_chars=args.max_focus_chars,
        include_error=args.include_error,
        train_wrapper=args.train_wrapper,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
