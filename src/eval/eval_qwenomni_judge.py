#!/usr/bin/env python3
"""E1 Layer-A second SER probe: Qwen3-Omni-30B-A3B-Instruct (cross-check emotion2vec).

Motivation (2026-06-21, user concern): emotion2vec is a single neural probe and may
carry its own bias (e.g. surprise prob-shift is 0.00 on BOTH systems -- is that the
synthesizer or the probe?). We re-judge the SAME synthesized clips with an
independent, stronger omni model, under TWO prompts:

  - prompt A (speech-only): judge emotion from VOICE ONLY, ignore the words.
      => a clean second measurement of "does prosody carry the target affect?"
  - prompt B (speech+text): judge from BOTH voice and transcript.
      => B - A = how much the JUDGE leans on text (ESD text is neutral => expect B ~ A).

Note this measures the JUDGE's text reliance, complementary to A-X2 which measures
whether the TTS MODEL leaks text emotion into acoustics.

Metrics per prompt (target affect of a case = the affect of its 'target' condition):
  - acc        : P(label == target_affect | target condition)          ~ SER accuracy
  - follow_gap : P(label==target_affect | target) - P(... | shuffle)   ~ E-SIM gap role
  - confusion  : target_affect -> predicted label (target condition)
  - unparsed_rate
And text_reliance = acc_B - acc_A.

Official API (github.com/QwenLM/Qwen3-Omni, verified 2026-06-21):
  Qwen3OmniMoeForConditionalGeneration + Qwen3OmniMoeProcessor + qwen_omni_utils.process_mm_info
  model.disable_talker() -> text-only, saves ~10GB. No system prompt for eval tasks.

Resumable: appends to qwenomni_raw.jsonl; re-run skips done (case_id,condition,prompt).

Usage:
  python e1_ser_qwenomni.py --manifest <run>/manifest.jsonl --wav_dir <run> \
      --out_dir <arch> --model_path ${PATHOS_CKPT_ROOT}/Qwen3-Omni-30B-A3B-Instruct \
      [--prompts AB] [--limit N]
"""
import os, sys, json, argparse, re, faulthandler
faulthandler.enable()  # dump C/python stack on segfault (silent crashes seen with this 30B MoE)

LABELS = ["happy", "sad", "angry", "surprise", "neutral"]

# normalization: many surface forms (zh + en) -> 5 canonical labels
ZH = {
    "高兴": "happy", "开心": "happy", "愉悦": "happy", "快乐": "happy", "喜悦": "happy",
    "悲伤": "sad", "难过": "sad", "伤心": "sad", "低落": "sad", "沮丧": "sad",
    "愤怒": "angry", "生气": "angry", "恼怒": "angry", "气愤": "angry",
    "惊讶": "surprise", "吃惊": "surprise", "震惊": "surprise", "惊奇": "surprise",
    "中性": "neutral", "平静": "neutral", "平淡": "neutral", "中立": "neutral", "无情感": "neutral",
}
EN = {
    "happy": "happy", "happiness": "happy", "joy": "happy", "joyful": "happy",
    "cheerful": "happy", "pleased": "happy", "excited": "happy", "delighted": "happy",
    "sad": "sad", "sadness": "sad", "sorrow": "sad", "unhappy": "sad", "depressed": "sad", "down": "sad",
    "angry": "angry", "anger": "angry", "mad": "angry", "furious": "angry", "irritated": "angry",
    "surprise": "surprise", "surprised": "surprise", "astonished": "surprise",
    "shocked": "surprise", "amazed": "surprise",
    "neutral": "neutral", "calm": "neutral", "flat": "neutral", "plain": "neutral",
}

# Chinese, user-facing prompts (ESD text is Chinese; Qwen handles zh well).
PROMPT_A = ("只依据说话人的声音、语气和语调来判断情感，完全忽略说的文字内容是什么。"
            "从下列五个里选一个最匹配的：高兴、悲伤、愤怒、惊讶、中性。只回答这一个词，不要解释。")
PROMPT_B_TMPL = ("这段语音说的文字内容是：「{t}」。请综合说话人的声音语气和这段文字的含义来判断情感，"
                 "从下列五个里选一个最匹配的：高兴、悲伤、愤怒、惊讶、中性。只回答这一个词，不要解释。")


def norm_label(text):
    if not text:
        return "other"
    t = text.strip().lower()
    for k, v in ZH.items():        # zh surface forms (match on raw, not lowered)
        if k in text:
            return v
    for k, v in EN.items():
        if re.search(r"\b" + re.escape(k) + r"\b", t):
            return v
    return "other"


def build_conv(wav_path, prompt):
    # No system prompt (official guidance for evaluation benchmarks).
    return [{"role": "user", "content": [
        {"type": "audio", "audio": wav_path},
        {"type": "text", "text": prompt},
    ]}]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--wav_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--prompts", default="AB", help="subset of {A,B}")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    want = [p for p in ["A", "B"] if p in args.prompts.upper()]

    rows = [json.loads(l) for l in open(args.manifest, encoding="utf-8")]
    if args.limit:
        rows = rows[:args.limit]

    raw_path = os.path.join(args.out_dir, "qwenomni_raw.jsonl")
    done = set()
    if os.path.exists(raw_path):
        for l in open(raw_path, encoding="utf-8"):
            try:
                d = json.loads(l)
                done.add((d["case_id"], d["condition"], d["prompt"]))
            except Exception:
                pass
    print(f"[qwenomni] {len(rows)} rows x {len(want)} prompts; resume skips {len(done)} done")

    # ---- load model (only if there is work to do) ----
    todo = [(r, p) for r in rows for p in want
            if (r["case_id"], r["condition"], p) not in done]
    if todo:
        import torch
        from transformers import Qwen3OmniMoeForConditionalGeneration, Qwen3OmniMoeProcessor
        from qwen_omni_utils import process_mm_info
        print(f"[qwenomni] loading {args.model_path} ({len(todo)} to infer)")
        # grouped_mm kernel is single-device; multi-card device_map=auto splits a MoE layer
        # across GPUs -> "tensors on different devices". Force the WHOLE model onto ONE card
        # ({"":0}); unlike auto this does NOT keep a conservative offload margin, so 30B
        # (~60GB) fits one 97GB H20. Override with QWENOMNI_DEVICE_MAP=auto if ever needed.
        _dm = os.environ.get("QWENOMNI_DEVICE_MAP", "single")
        device_map = {"": 0} if _dm == "single" else ("auto" if _dm == "auto" else _dm)
        print(f"[qwenomni] device_map={device_map} attn={os.environ.get('QWENOMNI_ATTN', 'eager')}")
        model = Qwen3OmniMoeForConditionalGeneration.from_pretrained(
            args.model_path, dtype="auto", device_map=device_map,
            attn_implementation=os.environ.get("QWENOMNI_ATTN", "eager"))
        try:
            model.disable_talker()
        except Exception as e:
            print(f"[warn] disable_talker: {e}")
        processor = Qwen3OmniMoeProcessor.from_pretrained(args.model_path)

        # GUARD: CPU/meta offload makes generate crash at C level (silent, no traceback).
        # Fail loudly here instead of a silent 50-min dead run.
        off = [n for n, pr in model.named_parameters() if pr.device.type in ("meta", "cpu")]
        if off:
            raise RuntimeError(
                f"{len(off)} params offloaded to cpu/meta (e.g. {off[:2]}). 30B does NOT fit "
                f"the current GPU(s). Set CUDA_VISIBLE_DEVICES to MORE *free* GPUs (check "
                f"nvidia-smi). Currently visible: CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}")
        print(f"[qwenomni] model fully on GPU (no offload). visible={os.environ.get('CUDA_VISIBLE_DEVICES')}")

        def judge(wav_path, prompt):
            conv = build_conv(wav_path, prompt)
            text = processor.apply_chat_template(conv, add_generation_prompt=True, tokenize=False)
            audios, images, videos = process_mm_info(conv, use_audio_in_video=False)
            inputs = processor(text=text, audio=audios, images=images, videos=videos,
                               return_tensors="pt", padding=True, use_audio_in_video=False)
            inputs = inputs.to(model.device).to(model.dtype)
            with torch.no_grad():
                gen = model.generate(**inputs, return_audio=False,
                                     thinker_return_dict_in_generate=True,
                                     do_sample=False, max_new_tokens=8,
                                     use_audio_in_video=False)
            # official API returns a tuple (thinker_output, talker_output);
            # thinker_output carries .sequences. Be robust to tuple/obj/tensor.
            tk = gen[0] if isinstance(gen, (tuple, list)) else gen
            seq_full = getattr(tk, "sequences", tk)
            seq = seq_full[:, inputs["input_ids"].shape[1]:]
            txt = processor.batch_decode(seq, skip_special_tokens=True,
                                         clean_up_tokenization_spaces=False)[0]
            return txt.strip()

        fout = open(raw_path, "a", encoding="utf-8")
        n = 0
        for r, p in todo:
            wp = os.path.join(args.wav_dir, r["wav"])
            if not os.path.exists(wp):
                continue
            prompt = PROMPT_A if p == "A" else PROMPT_B_TMPL.format(t=r.get("tts_text", ""))
            try:
                raw = judge(wp, prompt)
            except Exception as e:
                import traceback
                print(f"[warn] {r['case_id']} {r['condition']} {p}: {e}")
                traceback.print_exc()
                if n == 0:   # fail-fast: surface the real error instead of a silent 50-min run
                    print("[fatal] first inference failed; aborting (fix then re-run).")
                    raise
                continue
            lab = norm_label(raw)
            fout.write(json.dumps({
                "case_id": r["case_id"], "condition": r["condition"], "affect": r.get("affect"),
                "prompt": p, "raw": raw, "label": lab,
            }, ensure_ascii=False) + "\n")
            fout.flush()
            n += 1
            if n % 25 == 0:
                print(f"[qwenomni] inferred {n}/{len(todo)}")
        fout.close()

    # ---- aggregate metrics from raw.jsonl ----
    recs = [json.loads(l) for l in open(raw_path, encoding="utf-8")]
    lab = {}  # (case,cond,prompt) -> label
    tgt_aff = {}  # case -> target affect
    for d in recs:
        lab[(d["case_id"], d["condition"], d["prompt"])] = d["label"]
        if d["condition"] == "target":
            tgt_aff[d["case_id"]] = d["affect"]

    def metrics(p):
        cases = sorted(tgt_aff.keys())
        hit_t, hit_s, conf = [], [], {a: {b: 0 for b in LABELS + ["other"]} for a in LABELS}
        unparsed = 0
        for c in cases:
            ta = tgt_aff[c]
            lt = lab.get((c, "target", p))
            ls = lab.get((c, "shuffle", p))
            if lt is not None:
                hit_t.append(1 if lt == ta else 0)
                if ta in conf:
                    conf[ta][lt if lt in conf[ta] else "other"] += 1
                if lt == "other":
                    unparsed += 1
            if ls is not None:
                hit_s.append(1 if ls == ta else 0)
        acc = sum(hit_t) / len(hit_t) if hit_t else None
        gap = (sum(hit_t) / len(hit_t) - sum(hit_s) / len(hit_s)) if hit_t and hit_s else None
        # prune empty confusion rows
        conf = {a: {k: v for k, v in row.items() if v} for a, row in conf.items() if sum(row.values())}
        return {"acc": acc, "follow_gap": gap, "n_target": len(hit_t), "n_shuffle": len(hit_s),
                "unparsed_rate": (unparsed / len(hit_t)) if hit_t else None, "confusion": conf}

    res = {"model": "Qwen3-Omni-30B-A3B-Instruct", "chance_acc": round(1.0 / len(LABELS), 3)}
    for p in want:
        res[f"prompt_{p}"] = metrics(p)
    if "A" in want and "B" in want:
        a, b = res["prompt_A"]["acc"], res["prompt_B"]["acc"]
        res["text_reliance_accB_minus_accA"] = (b - a) if (a is not None and b is not None) else None

    json.dump(res, open(os.path.join(args.out_dir, "ser_qwenomni.json"), "w"),
              indent=2, ensure_ascii=False)
    print("[qwenomni] metrics ->", os.path.join(args.out_dir, "ser_qwenomni.json"))
    for p in want:
        m = res[f"prompt_{p}"]
        print(f"  prompt {p}: acc={m['acc']} follow_gap={m['follow_gap']} "
              f"(chance {res['chance_acc']}, n_t={m['n_target']})")
    if "text_reliance_accB_minus_accA" in res:
        print(f"  text_reliance (accB-accA) = {res['text_reliance_accB_minus_accA']}")


if __name__ == "__main__":
    main()
