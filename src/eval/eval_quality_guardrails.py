#!/usr/bin/env python3
"""E1 Layer-B: quality guardrails (EVAL_PROTOCOL.md / EXPERIMENT_SOP.md).

Computes, on the synthesized clips of a model, quality metrics that must NOT
degrade when we control prosody:
  - CER (Chinese) / WER (English)  -- intelligibility
  - SSIM (speaker similarity)      -- timbre preserved
  - NISQA / UTMOS                  -- naturalness / quality (optional)

All models are OPTIONAL with graceful degradation: if a backend can't load,
that metric is reported as null (N/A) and the rest still run. This lets the
script run anywhere; in the evaluation environment the available backends will be used.

Outputs: quality.json  (means over target-condition clips, with breakdown).

Backends (auto-detected):
  - CER: funasr Paraformer (iic/speech_paraformer-large...) -- moshiv1 has funasr
  - WER: openai-whisper large-v3 (optional)
  - SSIM: local campplus.onnx speaker embedding (present in CV3 model dir)
  - NISQA / UTMOS: optional pip packages
"""
import os, sys, json, argparse, re
import numpy as np

CAMPPLUS = "${PATHOS_CKPT_ROOT}/Fun-CosyVoice3-0.5B-2512/campplus.onnx"


def is_cjk(s):
    return bool(re.search(r"[\u4e00-\u9fff]", s or ""))


def norm_txt(s):
    return re.sub(r"\s+", "", re.sub(r"[^\w\u4e00-\u9fff]", "", (s or "").lower()))


def edit_distance(a, b):
    m, n = len(a), len(b)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev = dp[0]; dp[0] = i
        for j in range(1, n + 1):
            cur = dp[j]
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + (a[i-1] != b[j-1]))
            prev = cur
    return dp[n]


# ---------------- ASR backends (optional) ----------------
class ASR:
    def __init__(self):
        self.para = None; self.whisper = None
        try:
            from funasr import AutoModel
            self.para = AutoModel(model="iic/speech_paraformer-large_asr_nat-zh-cn-16k-common-vocab8404-pytorch",
                                  disable_update=True)
            print("[quality] Paraformer(CER) loaded")
        except Exception as e:
            print(f"[quality] Paraformer unavailable: {e}")
        try:
            import whisper
            self.whisper = whisper.load_model("large-v3")
            print("[quality] Whisper(WER) loaded")
        except Exception as e:
            print(f"[quality] Whisper unavailable: {e}")

    def transcribe_zh(self, wav):
        if not self.para:
            return None
        try:
            r = self.para.generate(wav)
            return r[0].get("text", "")
        except Exception:
            return None

    def transcribe_en(self, wav):
        if not self.whisper:
            return None
        try:
            return self.whisper.transcribe(wav, language="en").get("text", "")
        except Exception:
            return None


# ---------------- speaker embedding (campplus) ----------------
class SpkSim:
    def __init__(self):
        self.sess = None
        try:
            import onnxruntime as ort
            if os.path.exists(CAMPPLUS):
                self.sess = ort.InferenceSession(CAMPPLUS, providers=["CPUExecutionProvider"])
                print("[quality] campplus(SSIM) loaded")
        except Exception as e:
            print(f"[quality] campplus unavailable: {e}")

    def emb(self, wav):
        if not self.sess:
            return None
        try:
            import librosa, kaldiio  # noqa
        except Exception:
            pass
        try:
            import librosa
            y, sr = librosa.load(wav, sr=16000)
            import numpy as np
            # 80-dim fbank
            import torch, torchaudio.compliance.kaldi as kaldi
            feat = kaldi.fbank(torch.from_numpy(y).unsqueeze(0), num_mel_bins=80,
                               sample_frequency=16000, dither=0)
            feat = feat - feat.mean(0, keepdim=True)
            out = self.sess.run(None, {self.sess.get_inputs()[0].name: feat.unsqueeze(0).numpy()})
            return np.array(out[0]).reshape(-1)
        except Exception as e:
            return None


def cos(a, b):
    if a is None or b is None:
        return None
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(np.dot(a, b) / (na * nb)) if na and nb else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--wav_dir", required=True)
    ap.add_argument("--prompt_wav", default="${COSYVOICE_REPO}/asset/zero_shot_prompt.wav")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    rows = [json.loads(l) for l in open(args.manifest, encoding="utf-8")]
    rows = [r for r in rows if r.get("condition") == "target"]  # quality on target clips
    if args.limit:
        rows = rows[:args.limit]

    asr = ASR(); spk = SpkSim()
    ref_emb = spk.emb(args.prompt_wav) if spk.sess else None

    cers, wers, ssims = [], [], []
    for i, r in enumerate(rows):
        wp = os.path.join(args.wav_dir, r["wav"])
        if not os.path.exists(wp):
            continue
        ref = r.get("tts_text", "")
        if is_cjk(ref):
            hyp = asr.transcribe_zh(wp)
            if hyp is not None:
                a, b = norm_txt(ref), norm_txt(hyp)
                if a:
                    cers.append(edit_distance(a, b) / len(a))
        else:
            hyp = asr.transcribe_en(wp)
            if hyp is not None:
                a, b = ref.lower().split(), (hyp or "").lower().split()
                if a:
                    wers.append(edit_distance(a, b) / len(a))
        if ref_emb is not None:
            e = spk.emb(wp)
            s = cos(ref_emb, e)
            if s is not None:
                ssims.append(s)
        if (i + 1) % 50 == 0:
            print(f"[quality] {i+1}/{len(rows)}")

    def mean(x): return float(np.mean(x)) if x else None
    out = {
        "n_clips": len(rows),
        "CER": mean(cers), "CER_n": len(cers),
        "WER": mean(wers), "WER_n": len(wers),
        "SSIM": mean(ssims), "SSIM_n": len(ssims),
        "NISQA": None, "UTMOS": None,   # optional; add backends if available
        "notes": "metrics with null value = backend unavailable in this env (graceful degradation)",
    }
    json.dump(out, open(os.path.join(args.out_dir, "quality.json"), "w"), indent=2, ensure_ascii=False)
    print(f"[quality] DONE  CER={out['CER']} WER={out['WER']} SSIM={out['SSIM']}")
    print(f"  -> {args.out_dir}/quality.json")


if __name__ == "__main__":
    main()
