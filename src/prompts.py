#!/usr/bin/env python3
"""
Prompt templates, deterministic few-shot selection, and prediction
post-processing for SemEval-2027 Task 4 (Par-PARSEME).
"""

import json
import re
from pathlib import Path
from typing import Any

SYSTEM_PROMPT = (
    "You are an expert multilingual linguist specializing in literal paraphrasing of idioms.\n"
    "Given an input sentence:\n"
    "1. Detect the single idiomatic or figurative expression in the sentence.\n"
    "2. Replace ONLY that idiomatic expression with a natural, literal paraphrase in the exact same language.\n"
    "3. Preserve all non-idiomatic words, grammar, tense, and punctuation verbatim.\n"
    "4. Output ONLY the rewritten sentence. Do NOT include prefixes (such as 'Minimal:', 'Creative:', or 'Paraphrase:'), "
    "quotation marks, explanations, or extra lines."
)

SPAN_SYSTEM_PROMPT = (
    "You are an expert multilingual linguist specializing in literal paraphrasing of idioms.\n"
    "Given an input sentence, output EXACTLY two lines:\n"
    "Idiom: <exact figurative expression from the sentence>\n"
    "Paraphrase: <full sentence in the same language with ONLY that idiom replaced by its literal meaning>\n"
    "Preserve all non-idiomatic words, grammar, tense, and punctuation verbatim."
)

PREFIX_RE = re.compile(
    r"^(Minimal|Creative|Paraphrase|Output|Rewritten|Answer)\s*:\s*",
    re.IGNORECASE,
)


def select_few_shot_examples(
    train_jsonl_path: Path = Path("data/processed/train_split.jsonl"),
    target_langs: tuple[str, ...] = ("FR", "PL", "EL"),
) -> list[dict[str, str]]:
    """
    Deterministically pick 3 diverse cross-lingual examples (raw_text -> minimal_ref)
    from train_split.jsonl.
    """
    if not train_jsonl_path.exists():
        return []

    selected: dict[str, dict[str, str]] = {}
    with train_jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            lang = rec.get("lang", "")
            minimal = rec.get("minimal_ref")
            if lang in target_langs and lang not in selected and minimal:
                selected[lang] = {
                    "lang": lang,
                    "raw_text": rec["raw_text"],
                    "minimal_ref": minimal,
                }
            if len(selected) == len(target_langs):
                break

    return [selected[lang] for lang in target_langs if lang in selected]


def build_chat_messages(
    raw_text: str,
    few_shot_examples: list[dict[str, str]] | None = None,
    system_prompt: str = SYSTEM_PROMPT,
) -> list[dict[str, str]]:
    """Build chat messages in OpenAI/HuggingFace format for a single input."""
    messages: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]

    if few_shot_examples:
        for ex in few_shot_examples:
            messages.append({"role": "user", "content": ex["raw_text"]})
            messages.append({"role": "assistant", "content": ex["minimal_ref"]})

    messages.append({"role": "user", "content": raw_text})
    return messages


def format_chat_prompt(
    tokenizer: Any,
    messages: list[dict[str, str]],
    add_generation_prompt: bool = True,
) -> str:
    """
    Format chat messages with apply_chat_template, passing enable_thinking=False
    when supported (e.g., Qwen3) and falling back cleanly for other tokenizers.
    """
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
            enable_thinking=False,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
        )


def clean_prediction(pred: str, raw_text: str) -> str:
    """
    Strip Qwen3 </think> blocks, accidental prefixes, surrounding quotes,
    and extra newlines. Falls back to raw_text if the cleaned prediction is empty.
    """
    text = pred.strip()
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[-1].strip()
    if "\n" in text:
        text = text.splitlines()[0].strip()

    text = PREFIX_RE.sub("", text).strip()

    if len(text) >= 2 and (
        (text[0] == '"' and text[-1] == '"')
        or (text[0] == "'" and text[-1] == "'")
    ):
        text = text[1:-1].strip()

    return text if text else raw_text


def extract_span_and_paraphrase(pred: str, raw_text: str) -> tuple[str, str]:
    """
    Parse two-line 'Idiom: ...\\nParaphrase: ...' output, strip prefixes/quotes,
    and return (detected_idiom, clean_paraphrase).
    """
    text = pred.strip()
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[-1].strip()

    detected_idiom = ""
    paraphrase_line = ""
    for line in text.splitlines():
        s = line.strip()
        if s.lower().startswith("idiom:"):
            detected_idiom = s[len("idiom:"):].strip().strip("\"'")
        elif s.lower().startswith("paraphrase:"):
            paraphrase_line = s[len("paraphrase:"):].strip()

    if not paraphrase_line:
        paraphrase_line = text.splitlines()[-1].strip() if text else raw_text

    return detected_idiom, clean_prediction(paraphrase_line, raw_text)
