#!/usr/bin/env python3
"""Causal prosody sidecar utilities.

This module implements a compact, model-friendly causal variable schema derived
from the current Prosody SCM discussion:

    X/Zs/G/C/N -> F -> Pi -> A -> S -> Y

It is intentionally deterministic and dependency-light so it can run inside the
streaming pipeline in distributed data pipelines without calling remote LLM APIs.

Two use cases:
  1. Convert existing prompt sidecar H5 rows into causal sidecar records.
  2. Generate fallback causal sidecar JSON per sample during streaming pack.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple


UNKNOWN = "unknown"

SCHEMA_VERSION = "prosody_causal_sidecar_v1.1_utterance"

# ---------------------------------------------------------------------------
# Compact controlled vocabularies (Omni-friendly)
# ---------------------------------------------------------------------------
SCENE_VALUES = {
    "workplace", "family", "school", "service", "medical", "public",
    "online", "social", "fantasy", "conflict", "unknown",
}
RELATION_VALUES = {
    "authority_to_subordinate", "subordinate_to_authority", "peers",
    "intimate", "strangers", "service_relation", "unknown",
}
INTERACTION_VALUES = {"cooperative", "conflictual", "tense", "playful", "neutral", "unknown"}
TRIGGER_VALUES = {"success", "failure", "request", "refusal", "surprise", "joke", "conflict", "none", "unknown"}

SPEECH_ACT_VALUES = {
    "statement", "question", "request", "command", "agreement", "disagreement",
    "praise", "criticism", "complaint", "apology", "comfort", "joke", "threat", "unknown",
}
EMOTION_VALUES = {
    "neutral", "happy", "angry", "sad", "fearful", "surprised", "anxious",
    "excited", "frustrated", "disappointed", "calm", "unknown",
}
STANCE_VALUES = {
    "sincere", "sarcastic", "supportive", "hostile", "dominant", "submissive",
    "uncertain", "urgent", "calm", "unknown",
}
PRAGMATIC_VALUES = {"literal", "sarcastic", "rhetorical", "emphatic", "joking", "polite", "impolite", "unknown"}

PROMINENCE_VALUES = {"none", "weak", "strong", "contrastive", "unknown"}
CONTOUR_VALUES = {"rising", "falling", "flat", "rise_fall", "fall_rise", "unknown"}
STYLE_VALUES = {
    "normal", "whispering", "shouting", "laughing_voice", "crying_voice",
    "hesitant", "monotone", "dramatic", "unknown",
}
PITCH_VALUES = {"low", "medium", "high", "variable", "unknown"}
ENERGY_VALUES = {"low", "medium", "high", "unknown"}
SPEED_VALUES = {"slow", "normal", "fast", "unknown"}
EXPECTED_RESPONSE_VALUES = {
    "answer", "act", "apologize", "agree", "disagree", "explain", "comfort",
    "laugh", "stay_silent", "repair", "de_escalate", "unknown",
}


# ---------------------------------------------------------------------------
# Text helpers
# ---------------------------------------------------------------------------
def _s(x: Any) -> str:
    if x is None:
        return ""
    if isinstance(x, bytes):
        return x.decode("utf-8", "ignore")
    return str(x)


def _norm_text(*parts: Any) -> str:
    return " ".join(_s(p).strip() for p in parts if _s(p).strip())


def _contains(text: str, kws: Iterable[str]) -> bool:
    return any(k in text for k in kws)


def _clip01(x: Any, default: float = 0.5) -> float:
    try:
        v = float(x)
    except Exception:
        return default
    if v != v:
        return default
    return max(0.0, min(1.0, v))


def _bucket3(v: float, low_label: str = "low", mid_label: str = "medium", high_label: str = "high") -> str:
    if v < 0.35:
        return low_label
    if v > 0.65:
        return high_label
    return mid_label


DEFAULT_SOURCE = "heuristic_rule"
DEFAULT_METHOD = "keyword_match"
DEFAULT_VERSION = "2026-05-24"


def _field(value: str, confidence: float, evidence: str = "",
           source: str = DEFAULT_SOURCE, method: str = DEFAULT_METHOD,
           version: str = DEFAULT_VERSION) -> Dict[str, Any]:
    return {
        "value": value,
        "confidence": round(_clip01(confidence), 3),
        "evidence": evidence[:240],
        "source": source,
        "method": method,
        "version": version,
    }


def _ensure_vocab(v: str, allowed: set[str], default: str = UNKNOWN) -> str:
    return v if v in allowed else default


# ---------------------------------------------------------------------------
# Heuristic label inference
# ---------------------------------------------------------------------------
def infer_scene(scene_text: str, role_text: str = "") -> Tuple[str, float, str]:
    t = _norm_text(scene_text, role_text).lower()
    if _contains(t, ["公司", "办公室", "会议", "老板", "员工", "项目", "deadline", "工作", "职场"]):
        return "workplace", 0.72, "scene/role indicates workplace"
    if _contains(t, ["家", "母亲", "父亲", "孩子", "家庭", "父母"]):
        return "family", 0.72, "family role words"
    if _contains(t, ["学校", "老师", "学生", "课堂", "考试"]):
        return "school", 0.72, "education role words"
    if _contains(t, ["客服", "顾客", "客户", "服务", "店", "餐厅"]):
        return "service", 0.70, "service interaction words"
    if _contains(t, ["医院", "医生", "病人", "患者"]):
        return "medical", 0.72, "medical role words"
    if _contains(t, ["酒馆", "城堡", "魔法", "传说", "古老", "冒险", "骑士"]):
        return "fantasy", 0.70, "fantasy/story scene words"
    if _contains(t, ["争吵", "冲突", "威胁", "审讯", "指责", "批评"]):
        return "conflict", 0.70, "conflict words"
    if t:
        return "unknown", 0.35, "scene text present but not classifiable"
    return "unknown", 0.10, "no scene evidence"


def infer_context(scene_text: str, role_text: str, text: str) -> Dict[str, Dict[str, Any]]:
    scene, sc_conf, sc_ev = infer_scene(scene_text, role_text)
    all_text = _norm_text(scene_text, role_text, text)

    relation = "unknown"; r_conf = 0.20; r_ev = "no relation evidence"
    if _contains(all_text, ["老板", "上司", "老师", "父亲", "母亲", "领导", "长官"]):
        relation, r_conf, r_ev = "authority_to_subordinate", 0.70, "authority role words"
    elif _contains(all_text, ["下属", "学生", "孩子", "员工"]):
        relation, r_conf, r_ev = "subordinate_to_authority", 0.60, "subordinate role words"
    elif _contains(all_text, ["朋友", "同事", "伙伴", "队友"]):
        relation, r_conf, r_ev = "peers", 0.65, "peer role words"
    elif _contains(all_text, ["爱人", "恋人", "伴侣", "亲密"]):
        relation, r_conf, r_ev = "intimate", 0.70, "intimate relation words"
    elif _contains(all_text, ["陌生人"]):
        relation, r_conf, r_ev = "strangers", 0.65, "stranger role word"
    elif _contains(all_text, ["顾客", "客服", "服务员", "客户"]):
        relation, r_conf, r_ev = "service_relation", 0.70, "service role words"

    interaction = "neutral"; i_conf = 0.42; i_ev = "default neutral"
    if _contains(all_text, ["争吵", "冲突", "指责", "批评", "愤怒", "生气", "威胁", "审讯", "失败"]):
        interaction, i_conf, i_ev = "conflictual", 0.70, "conflict/negative event words"
    elif _contains(all_text, ["紧张", "不安", "害怕", "担心", "神秘"]):
        interaction, i_conf, i_ev = "tense", 0.65, "tense/anxious words"
    elif _contains(all_text, ["玩笑", "打趣", "轻松", "笑"]):
        interaction, i_conf, i_ev = "playful", 0.65, "joke/play words"
    elif _contains(all_text, ["合作", "支持", "安慰", "感谢", "帮助"]):
        interaction, i_conf, i_ev = "cooperative", 0.65, "cooperative/support words"

    trigger = "none"; t_conf = 0.40; t_ev = "no explicit trigger"
    if _contains(all_text, ["成功", "表扬", "称赞", "好消息", "完成"]):
        trigger, t_conf, t_ev = "success", 0.68, "success/praise words"
    elif _contains(all_text, ["失败", "出错", "错", "未完成", "迟到", "deadline", "责备"]):
        trigger, t_conf, t_ev = "failure", 0.70, "failure/blame words"
    elif _contains(all_text, ["请求", "帮", "请", "能不能", "可不可以"]):
        trigger, t_conf, t_ev = "request", 0.62, "request words"
    elif _contains(all_text, ["拒绝", "不行", "不能", "不要"]):
        trigger, t_conf, t_ev = "refusal", 0.62, "refusal words"
    elif _contains(all_text, ["惊讶", "突然", "意外", "没想到"]):
        trigger, t_conf, t_ev = "surprise", 0.62, "surprise words"
    elif _contains(all_text, ["玩笑", "笑话", "打趣"]):
        trigger, t_conf, t_ev = "joke", 0.62, "joke words"
    elif _contains(all_text, ["争吵", "冲突", "威胁", "审讯", "指控"]):
        trigger, t_conf, t_ev = "conflict", 0.68, "conflict words"

    return {
        "scene": _field(_ensure_vocab(scene, SCENE_VALUES), sc_conf, sc_ev),
        "relation": _field(_ensure_vocab(relation, RELATION_VALUES), r_conf, r_ev),
        "interaction": _field(_ensure_vocab(interaction, INTERACTION_VALUES), i_conf, i_ev),
        "trigger": _field(_ensure_vocab(trigger, TRIGGER_VALUES), t_conf, t_ev),
    }


def infer_emotion(psychological_state: str, semantic_description: str, emotion_vec: Optional[List[float]] = None) -> Tuple[str, float, str]:
    t = _norm_text(psychological_state, semantic_description).lower()
    if _contains(t, ["愤怒", "生气", "恼火", "怒", "不满"]):
        return "angry", 0.78, "emotion words indicate anger"
    if _contains(t, ["开心", "高兴", "愉悦", "快乐", "兴奋", "喜悦"]):
        return "happy" if not _contains(t, ["兴奋"]) else "excited", 0.76, "positive emotion words"
    if _contains(t, ["悲伤", "难过", "失落", "沮丧"]):
        return "sad", 0.74, "sadness words"
    if _contains(t, ["害怕", "恐惧", "惊恐"]):
        return "fearful", 0.74, "fear words"
    if _contains(t, ["惊讶", "吃惊", "震惊"]):
        return "surprised", 0.72, "surprise words"
    if _contains(t, ["焦虑", "紧张", "不安"]):
        return "anxious", 0.72, "anxiety/tension words"
    if _contains(t, ["失望"]):
        return "disappointed", 0.70, "disappointment word"
    if _contains(t, ["平静", "冷静", "克制"]):
        return "calm", 0.68, "calm words"
    if emotion_vec is not None and len(emotion_vec) >= 3:
        intensity, valence, arousal = float(emotion_vec[0]), float(emotion_vec[1]), float(emotion_vec[2])
        # old sidecar emotion_vec often uses [intensity,valence,arousal,dominance] in [0,1]
        if arousal > 0.70 and valence < 0.40:
            return "angry", 0.55, "VAD high arousal + low valence"
        if arousal > 0.70 and valence >= 0.55:
            return "excited", 0.55, "VAD high arousal + positive valence"
        if valence < 0.35 and arousal < 0.55:
            return "sad", 0.52, "VAD low valence"
        if valence >= 0.60:
            return "happy", 0.52, "VAD positive valence"
    if t:
        return "neutral", 0.38, "emotion text weak/ambiguous"
    return "unknown", 0.10, "no emotion evidence"


def infer_function(text: str, scene_text: str, psychological_state: str, semantic_description: str,
                   emotion_vec: Optional[List[float]] = None) -> Dict[str, Dict[str, Any]]:
    all_text = _norm_text(text, scene_text, psychological_state, semantic_description)
    txt = all_text.lower()
    # speech act
    act = "statement"; act_conf = 0.45; act_ev = "default statement"
    if "?" in text or _contains(text, ["吗", "呢", "是不是", "为什么", "怎么", "谁", "什么"]):
        act, act_conf, act_ev = "question", 0.72, "question marker in text"
    elif _contains(txt, ["请", "帮", "能不能", "可不可以", "麻烦"]):
        act, act_conf, act_ev = "request", 0.65, "request words"
    elif _contains(txt, ["必须", "马上", "立刻", "别", "不要", "给我"]):
        act, act_conf, act_ev = "command", 0.65, "imperative words"
    elif _contains(txt, ["警告", "小心", "否则", "威胁"]):
        act, act_conf, act_ev = "threat", 0.65, "warning/threat words"
    elif _contains(txt, ["谢谢", "感谢"]):
        act, act_conf, act_ev = "agreement" if _contains(txt, ["同意"]) else "statement", 0.60, "thanks/agreement words"
    elif _contains(txt, ["对不起", "抱歉"]):
        act, act_conf, act_ev = "apology", 0.70, "apology words"
    elif _contains(txt, ["不错", "很好", "真棒", "厉害", "表扬", "称赞"]):
        act, act_conf, act_ev = "praise", 0.62, "praise words"
    elif _contains(txt, ["批评", "责备", "错了", "怎么搞", "太差", "失职"]):
        act, act_conf, act_ev = "criticism", 0.66, "criticism words"
    elif _contains(txt, ["抱怨", "烦", "讨厌", "不满"]):
        act, act_conf, act_ev = "complaint", 0.62, "complaint words"
    elif _contains(txt, ["不同意", "不是", "不对", "反对"]):
        act, act_conf, act_ev = "disagreement", 0.62, "disagreement words"
    elif _contains(txt, ["玩笑", "哈哈", "开玩笑"]):
        act, act_conf, act_ev = "joke", 0.62, "joke words"
    elif _contains(txt, ["别担心", "没事", "会好的", "安慰"]):
        act, act_conf, act_ev = "comfort", 0.62, "comfort words"

    emo, emo_conf, emo_ev = infer_emotion(psychological_state, semantic_description, emotion_vec)

    # stance
    stance = "sincere"; st_conf = 0.40; st_ev = "default sincere"
    if _contains(txt, ["讽刺", "反讽", "阴阳怪气", "冷笑"]):
        stance, st_conf, st_ev = "sarcastic", 0.72, "sarcasm words"
    elif emo in {"angry", "frustrated"} or act in {"criticism", "threat", "complaint"}:
        stance, st_conf, st_ev = "hostile" if act in {"threat", "criticism"} else "dominant", 0.62, "negative/high power function"
    elif _contains(txt, ["支持", "鼓励", "安慰"]):
        stance, st_conf, st_ev = "supportive", 0.65, "support words"
    elif _contains(txt, ["也许", "可能", "不确定", "犹豫"]):
        stance, st_conf, st_ev = "uncertain", 0.65, "uncertainty words"
    elif _contains(txt, ["急", "赶快", "马上", "立刻"]):
        stance, st_conf, st_ev = "urgent", 0.65, "urgency words"
    elif emo in {"calm", "neutral"}:
        stance, st_conf, st_ev = "calm", 0.50, "calm/neutral emotion"

    # pragmatic mode
    prag = "literal"; pr_conf = 0.42; pr_ev = "default literal"
    if stance == "sarcastic" or _contains(txt, ["讽刺", "反讽", "阴阳怪气"]):
        prag, pr_conf, pr_ev = "sarcastic", 0.72, "sarcasm evidence"
    elif act == "question" and _contains(txt, ["难道", "岂不是", "怎么会"]):
        prag, pr_conf, pr_ev = "rhetorical", 0.65, "rhetorical question words"
    elif _contains(txt, ["非常", "特别", "真的", "绝对", "强调"]):
        prag, pr_conf, pr_ev = "emphatic", 0.60, "emphasis words"
    elif act == "joke" or _contains(txt, ["玩笑", "哈哈"]):
        prag, pr_conf, pr_ev = "joking", 0.65, "joke words"
    elif _contains(txt, ["请", "麻烦", "谢谢"]):
        prag, pr_conf, pr_ev = "polite", 0.58, "polite words"
    elif _contains(txt, ["滚", "废物", "蠢", "闭嘴"]):
        prag, pr_conf, pr_ev = "impolite", 0.70, "impolite words"

    return {
        "speech_act": _field(_ensure_vocab(act, SPEECH_ACT_VALUES), act_conf, act_ev),
        "emotion": _field(_ensure_vocab(emo, EMOTION_VALUES), emo_conf, emo_ev),
        "stance": _field(_ensure_vocab(stance, STANCE_VALUES), st_conf, st_ev),
        "pragmatic_mode": _field(_ensure_vocab(prag, PRAGMATIC_VALUES), pr_conf, pr_ev),
    }


def infer_prosody_and_acoustics(psychological_state: str, timbre_description: str,
                                prosody_vec: Optional[List[float]] = None,
                                function: Optional[Mapping[str, Any]] = None) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    txt = _norm_text(psychological_state, timbre_description).lower()
    emotion = "unknown"
    act = "unknown"
    if function:
        emotion = function.get("emotion", {}).get("value", "unknown")
        act = function.get("speech_act", {}).get("value", "unknown")

    # acoustics from old prosody_control_vec [speed_ratio, pitch_shift, pitch_range, energy, dyn]
    pitch = "unknown"; pitch_conf = 0.20; pitch_ev = "no pitch evidence"
    energy = "unknown"; energy_conf = 0.20; energy_ev = "no energy evidence"
    speed = "unknown"; speed_conf = 0.20; speed_ev = "no speed evidence"
    if prosody_vec is not None and len(prosody_vec) >= 4:
        speed_ratio = float(prosody_vec[0])
        pitch_shift = float(prosody_vec[1])
        pitch_range = float(prosody_vec[2])
        energy_scale = float(prosody_vec[3])
        speed = "fast" if speed_ratio > 1.12 else "slow" if speed_ratio < 0.88 else "normal"
        speed_conf, speed_ev = 0.62, "prosody_control_vec speed_ratio"
        if abs(pitch_shift) > 2.0 or pitch_range > 1.20:
            pitch = "variable" if pitch_range > 1.20 else "high"
        elif pitch_shift < -2.0:
            pitch = "low"
        else:
            pitch = "medium"
        pitch_conf, pitch_ev = 0.62, "prosody_control_vec pitch fields"
        energy = "high" if energy_scale > 1.20 else "low" if energy_scale < 0.80 else "medium"
        energy_conf, energy_ev = 0.62, "prosody_control_vec energy_scale"

    if _contains(txt, ["高亢", "尖锐", "明亮", "清脆"]):
        pitch, pitch_conf, pitch_ev = "high", max(pitch_conf, 0.68), "timbre words indicate high pitch"
    if _contains(txt, ["低沉", "浑厚"]):
        pitch, pitch_conf, pitch_ev = "low", max(pitch_conf, 0.68), "timbre words indicate low pitch"
    if _contains(txt, ["有力", "大声", "饱满", "喊"]):
        energy, energy_conf, energy_ev = "high", max(energy_conf, 0.68), "energy words"
    if _contains(txt, ["轻柔", "低声", "克制", "耳语"]):
        energy, energy_conf, energy_ev = "low", max(energy_conf, 0.66), "soft/low voice words"
    if _contains(txt, ["急促", "快速"]):
        speed, speed_conf, speed_ev = "fast", max(speed_conf, 0.66), "fast speech words"
    if _contains(txt, ["缓慢", "拖长"]):
        speed, speed_conf, speed_ev = "slow", max(speed_conf, 0.66), "slow speech words"

    prominence = "weak"; prom_conf = 0.42; prom_ev = "default weak prominence"
    if emotion in {"angry", "excited", "surprised"} or act in {"command", "criticism", "threat"}:
        prominence, prom_conf, prom_ev = "strong", 0.62, "high arousal/function suggests strong prominence"
    if function and function.get("pragmatic_mode", {}).get("value") == "sarcastic":
        prominence, prom_conf, prom_ev = "contrastive", 0.62, "sarcastic mode often uses contrastive prominence"
    if _contains(txt, ["强调", "重音", "强烈"]):
        prominence, prom_conf, prom_ev = "strong", max(prom_conf, 0.70), "explicit prominence words"

    contour = "flat"; contour_conf = 0.38; contour_ev = "default flat"
    if act == "question":
        contour, contour_conf, contour_ev = "rising", 0.58, "question function"
    elif emotion in {"angry", "sad", "disappointed", "calm"}:
        contour, contour_conf, contour_ev = "falling", 0.52, "emotion/function suggests falling contour"
    elif emotion in {"surprised", "excited"}:
        contour, contour_conf, contour_ev = "rise_fall", 0.52, "surprised/excited function"
    if _contains(txt, ["上扬", "升调"]):
        contour, contour_conf, contour_ev = "rising", max(contour_conf, 0.70), "explicit rising contour words"
    if _contains(txt, ["下降", "降调", "低落"]):
        contour, contour_conf, contour_ev = "falling", max(contour_conf, 0.70), "explicit falling contour words"
    if _contains(txt, ["颤抖", "波动", "起伏"]):
        contour, contour_conf, contour_ev = "fall_rise", max(contour_conf, 0.58), "trembling/variable contour words"

    style = "normal"; style_conf = 0.42; style_ev = "default normal"
    if _contains(txt, ["低声", "耳语"]):
        style, style_conf, style_ev = "whispering", 0.70, "whisper/low voice words"
    elif _contains(txt, ["喊", "大声"]):
        style, style_conf, style_ev = "shouting", 0.68, "shouting words"
    elif _contains(txt, ["笑", "带笑"]):
        style, style_conf, style_ev = "laughing_voice", 0.65, "laughing voice words"
    elif _contains(txt, ["哭", "哽咽"]):
        style, style_conf, style_ev = "crying_voice", 0.65, "crying voice words"
    elif _contains(txt, ["犹豫", "迟疑", "断续"]):
        style, style_conf, style_ev = "hesitant", 0.65, "hesitation words"
    elif _contains(txt, ["单调", "平淡"]):
        style, style_conf, style_ev = "monotone", 0.62, "monotone words"
    elif _contains(txt, ["夸张", "戏剧"]):
        style, style_conf, style_ev = "dramatic", 0.62, "dramatic words"

    prosody = {
        "prominence": _field(_ensure_vocab(prominence, PROMINENCE_VALUES), prom_conf, prom_ev),
        "intonation_contour": _field(_ensure_vocab(contour, CONTOUR_VALUES), contour_conf, contour_ev),
        "speaking_style": _field(_ensure_vocab(style, STYLE_VALUES), style_conf, style_ev),
    }
    acoustics = {
        "pitch": _field(_ensure_vocab(pitch, PITCH_VALUES), pitch_conf, pitch_ev),
        "energy": _field(_ensure_vocab(energy, ENERGY_VALUES), energy_conf, energy_ev),
        "speed": _field(_ensure_vocab(speed, SPEED_VALUES), speed_conf, speed_ev),
    }
    return prosody, acoustics


def infer_listener(function: Mapping[str, Any], context: Mapping[str, Any]) -> Dict[str, Dict[str, Any]]:
    act = function.get("speech_act", {}).get("value", UNKNOWN)
    emotion = function.get("emotion", {}).get("value", UNKNOWN)
    stance = function.get("stance", {}).get("value", UNKNOWN)

    intent_map = {
        "question": "ask", "request": "request_action", "command": "order_action",
        "criticism": "criticize", "praise": "praise", "comfort": "comfort",
        "joke": "joke", "threat": "threaten", "apology": "apologize",
        "statement": "inform",
    }
    expected_map = {
        "question": "answer", "request": "act", "command": "act", "criticism": "explain",
        "praise": "agree", "comfort": "comfort", "joke": "laugh", "threat": "de_escalate",
        "apology": "agree", "complaint": "explain", "disagreement": "repair",
    }
    perceived_intent = intent_map.get(act, "unknown")
    expected = expected_map.get(act, "unknown")
    if stance in {"hostile", "dominant"} and act in {"criticism", "threat", "command"}:
        expected = "de_escalate"
    return {
        "perceived_intent": _field(perceived_intent, 0.55 if perceived_intent != "unknown" else 0.20, "mapped from speaker_function.speech_act"),
        "perceived_emotion": _field(_ensure_vocab(emotion, EMOTION_VALUES), 0.58 if emotion != "unknown" else 0.20, "mapped from speaker_function.emotion"),
        "expected_response": _field(_ensure_vocab(expected, EXPECTED_RESPONSE_VALUES), 0.50 if expected != "unknown" else 0.20, "mapped from function/context"),
    }


def build_instruction(causal: Mapping[str, Any], *, max_chars: int = 220) -> str:
    """Render compact causal sidecar into a Chinese instruction string."""
    ctx = causal.get("context", {})
    fn = causal.get("speaker_function", {})
    pr = causal.get("prosody", {})
    ac = causal.get("acoustics", {})
    yi = causal.get("listener_interpretation", {})

    def val(obj, key: str) -> str:
        return obj.get(key, {}).get("value", UNKNOWN)

    parts: List[str] = []
    scene = val(ctx, "scene")
    interaction = val(ctx, "interaction")
    trigger = val(ctx, "trigger")
    if scene != UNKNOWN or interaction != UNKNOWN or trigger not in {UNKNOWN, "none"}:
        bits = []
        if scene != UNKNOWN:
            bits.append(f"场景={scene}")
        if interaction != UNKNOWN:
            bits.append(f"互动={interaction}")
        if trigger not in {UNKNOWN, "none"}:
            bits.append(f"触发={trigger}")
        parts.append("[语境] " + "，".join(bits) + "。")

    fbits = []
    for k, zh in [("speech_act", "言语行为"), ("emotion", "情绪"), ("stance", "态度"), ("pragmatic_mode", "语用")]:
        v = val(fn, k)
        if v != UNKNOWN:
            fbits.append(f"{zh}={v}")
    if fbits:
        parts.append("[交际功能] " + "，".join(fbits) + "。")

    pbits = []
    for k, zh in [("prominence", "重音"), ("intonation_contour", "轮廓"), ("speaking_style", "风格")]:
        v = val(pr, k)
        if v != UNKNOWN:
            pbits.append(f"{zh}={v}")
    if pbits:
        parts.append("[语调结构] " + "，".join(pbits) + "。")

    abits = []
    for k, zh in [("pitch", "音高"), ("energy", "能量"), ("speed", "语速")]:
        v = val(ac, k)
        if v != UNKNOWN:
            abits.append(f"{zh}={v}")
    if abits:
        parts.append("[声学实现] " + "，".join(abits) + "。")

    ybits = []
    for k, zh in [("perceived_intent", "听者意图"), ("perceived_emotion", "听者情绪"), ("expected_response", "期望回应")]:
        v = val(yi, k)
        if v != UNKNOWN:
            ybits.append(f"{zh}={v}")
    if ybits:
        parts.append("[听者解释] " + "，".join(ybits) + "。")

    s = "".join(parts).strip()
    if len(s) > max_chars:
        # keep most train-useful parts: function + prosody + acoustics
        keep = [p for p in parts if p.startswith("[交际功能]") or p.startswith("[语调结构]") or p.startswith("[声学实现]")]
        s = "".join(keep).strip()
    return s[:max_chars]


def build_causal_sidecar(
    *,
    audio_path: str = "",
    text: str = "",
    scene_context: str = "",
    psychological_state: str = "",
    timbre_description: str = "",
    semantic_description: str = "",
    role: str = "",
    emotion_vec: Optional[List[float]] = None,
    prosody_control_vec: Optional[List[float]] = None,
    source: str = "heuristic",
) -> Dict[str, Any]:
    """Build compact causal sidecar from available old sidecar fields."""
    context = infer_context(scene_context, role, text)
    function = infer_function(text, scene_context, psychological_state, semantic_description, emotion_vec)
    prosody, acoustics = infer_prosody_and_acoustics(
        psychological_state, timbre_description, prosody_control_vec, function
    )
    listener = infer_listener(function, context)

    confs = []
    for group in (context, function, prosody, acoustics, listener):
        for v in group.values():
            if isinstance(v, Mapping):
                confs.append(float(v.get("confidence", 0.0)))
    overall = round(sum(confs) / max(1, len(confs)), 3)

    causal: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "source": source,
        "method": "rule_from_prompt_sidecar",
        "version": DEFAULT_VERSION,
        "audio_path": audio_path,
        "context": context,
        "speaker_function": function,
        "prosody": prosody,
        "acoustics": acoustics,
        "listener_interpretation": listener,
        "evidence": {
            "visual": scene_context[:240],
            "audio": _norm_text(psychological_state, timbre_description)[:240],
            "text": text[:240],
        },
        "overall_confidence": overall,
    }
    causal["instruction_text"] = build_instruction(causal)
    return causal


def sidecar_path_for_audio(sidecar_dir: str, audio_path_or_stem: str, shard: bool = True) -> str:
    """Compute path for <stem>.causal.json.

    NOBUG-compliant: 默认走 shard 分桶 <sidecar_dir>/<stem[:2]>/<stem>.causal.json，
    避免单目录百万级文件触发 CFS 元数据雪崩（nobug 错误 11/12）。
    """
    stem = Path(audio_path_or_stem).stem
    if shard and stem:
        bucket = stem[:2] if len(stem) >= 2 else stem
        return os.path.join(sidecar_dir, bucket, stem + ".causal.json")
    return os.path.join(sidecar_dir, stem + ".causal.json")


def load_sidecar_json(sidecar_dir: str, audio_path_or_stem: str) -> Optional[Dict[str, Any]]:
    """Load sidecar JSON. 同时尝试 shard 与 flat 两种布局，优先 shard。"""
    for shard in (True, False):
        p = sidecar_path_for_audio(sidecar_dir, audio_path_or_stem, shard=shard)
        try:
            with open(p, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            continue
    return None


def save_sidecar_json(sidecar_dir: str, audio_path_or_stem: str, sidecar: Mapping[str, Any],
                       shard: bool = True) -> str:
    """Save sidecar JSON. 默认 shard 分桶；写入用 .tmp + os.replace 保证原子性。"""
    p = sidecar_path_for_audio(sidecar_dir, audio_path_or_stem, shard=shard)
    os.makedirs(os.path.dirname(p) or sidecar_dir, exist_ok=True)
    tmp = p + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(sidecar, f, ensure_ascii=False, separators=(",", ":"))
        f.write("\n")
    os.replace(tmp, p)
    return p


def build_sidecar_for_streaming_sample(
    *,
    stem: str,
    text: str,
    duration: float = 0.0,
    existing_dir: str = "",
    generate: bool = True,
) -> Optional[Dict[str, Any]]:
    """Load or generate a compact causal sidecar for streaming Stage3.

    Streaming manifest currently only has audio_path + text, so this fallback is
    intentionally conservative. Rich C/F/Y should be generated offline from video
    or old prompt-sidecar where available.
    """
    if existing_dir:
        loaded = load_sidecar_json(existing_dir, stem)
        if loaded:
            return loaded
    if not generate:
        return None
    return build_causal_sidecar(audio_path=stem, text=text, source="streaming_heuristic")


if __name__ == "__main__":
    # tiny smoke
    c = build_causal_sidecar(
        audio_path="demo.wav",
        text="你为什么还没完成？",
        scene_context="办公室里，老板质问员工项目延期。",
        psychological_state="生气且急迫",
        timbre_description="高能量，语速较快，音高变化明显",
        emotion_vec=[0.8, 0.2, 0.8, 0.7],
        prosody_control_vec=[1.2, 2.5, 1.3, 1.4, 0.7],
    )
    print(json.dumps(c, ensure_ascii=False, indent=2))
