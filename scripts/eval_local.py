#!/usr/bin/env python3
"""
Local evaluation script for SemEval-2027 Task 4 (Par-PARSEME).
Validates system predictions against test.system.schema.json, computes
the official MWE-deletion-gated BERTScore (exact logic from evaluate.py),
and writes a Markdown summary table to outputs/eval_summary.md.
"""

import argparse
import difflib
import json
import re
from itertools import compress
from pathlib import Path
from typing import Any

import jsonschema

SCHEMA_PATH = Path("data/raw/par-parseme/tools/test.system.schema.json")
DEFAULT_OUTPUT = Path("outputs/eval_summary.md")
_PUNCT_STRIP_RE = re.compile(r"^[^\w]+|[^\w]+$", re.UNICODE)


def _strip_punct(tok: str) -> str:
    return _PUNCT_STRIP_RE.sub("", tok)


def get_ja_tokenizer() -> Any:
    """Return spacy ja_core_news_sm, janome Tokenizer, or char-bigram fallback."""
    try:
        import spacy
        return spacy.load("ja_core_news_sm")
    except Exception:
        pass
    try:
        from janome.tokenizer import Tokenizer
        jt = Tokenizer()
        return lambda text: [t.surface for t in jt.tokenize(text)]
    except Exception:
        pass

    def _char_bigrams(text: str) -> list[str]:
        s = re.sub(r"\s+", "", text)
        if len(s) <= 1:
            return [s] if s else []
        return [s[i : i + 2] for i in range(len(s) - 1)]

    return _char_bigrams


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def validate_prediction_schema(pred_path: Path, schema: dict[str, Any]) -> None:
    """Validate a test.system.json file against the official JSON schema."""
    data = load_json(pred_path)
    jsonschema.validate(instance=data, schema=schema)


def merge_special_case(tokens: list[str]) -> list[str]:
    """Merge French clitic "d'" and hyphen-prefixed tokens (from evaluate.py)."""
    merged: list[str] = []
    i = 0
    while i < len(tokens):
        if i + 1 < len(tokens) and (tokens[i] == "d'" or tokens[i + 1].startswith("-")):
            merged.append(tokens[i] + tokens[i + 1])
            i += 2
        else:
            merged.append(tokens[i])
            i += 1
    return merged


def extract_mwe_tokens(annotated_text: str, is_ja: bool, ja_tok: Any = None) -> list[str]:
    """Extract MWE tokens inside [[...]] segments (from evaluate.py)."""
    matches = re.findall(r"\[\[(.*?)\]\]", annotated_text)
    tokens: list[str] = []
    if is_ja and ja_tok is None:
        ja_tok = get_ja_tokenizer()
    for match in matches:
        elements = match.strip().split()
        if is_ja:
            for element in elements:
                tokens.extend(str(tok) for tok in ja_tok(element))
        else:
            tokens.extend(_strip_punct(el) for el in elements if _strip_punct(el))
    return merge_special_case(tokens)


def has_mwe_been_deleted(item: dict[str, str], is_ja: bool, ja_tok: Any = None) -> bool:
    """
    Return True if at least one MWE token from [[...]] is missing or replaced
    in prediction compared to raw_text (matching evaluate.py SequenceMatcher + punct strip).
    """
    if is_ja and ja_tok is None:
        ja_tok = get_ja_tokenizer()
    mwe_tokens = extract_mwe_tokens(item["text"], is_ja, ja_tok)
    if not mwe_tokens:
        return False

    if is_ja:
        orig_tokens = [str(tok) for tok in ja_tok(item["raw_text"])]
        pred_tokens = [str(tok) for tok in ja_tok(item["prediction"])]
    else:
        orig_tokens = merge_special_case(item["raw_text"].split())
        pred_tokens = merge_special_case(item["prediction"].split())

    matcher = difflib.SequenceMatcher(None, orig_tokens, pred_tokens)
    removed_tokens: list[str] = []
    for tag, i1, i2, _j1, _j2 in matcher.get_opcodes():
        if tag in {"delete", "replace"}:
            for tok in orig_tokens[i1:i2]:
                cleaned = _strip_punct(tok)
                if cleaned:
                    removed_tokens.append(cleaned)

    mwe_set = set(mwe_tokens)
    return any(tok in mwe_set for tok in removed_tokens)


def evaluate_language(
    gold_path: Path,
    pred_path: Path,
    schema: dict[str, Any],
    is_ja: bool = False,
    ja_tok: Any = None,
) -> dict[str, Any]:
    """Validate and score a single language's predictions."""
    validate_prediction_schema(pred_path, schema)

    gold_list = load_json(gold_path)
    pred_list = load_json(pred_path)
    pred_map = {item["source_sent_id"]: item["prediction"] for item in pred_list}

    predictions, refs_creative, refs_minimal, mask = [], [], [], []
    for gold_item in gold_list:
        sid = gold_item["source_sent_id"]
        if sid not in pred_map:
            raise KeyError(f"Missing prediction for source_sent_id={sid} in {pred_path}")

        labels = gold_item.get("label", [])
        ref_c, ref_m = None, None
        for lbl in labels:
            if lbl.startswith("Creative:"):
                ref_c = lbl[len("Creative:"):].strip() or None
            elif lbl.startswith("Minimal:"):
                ref_m = lbl[len("Minimal:"):].strip() or None
        if not ref_c and ref_m:
            ref_c = ref_m
        elif not ref_m and ref_c:
            ref_m = ref_c

        merged_item = {
            "text": gold_item["text"],
            "raw_text": gold_item["raw_text"],
            "prediction": pred_map[sid],
        }
        predictions.append(pred_map[sid])
        refs_creative.append(ref_c or "")
        refs_minimal.append(ref_m or "")
        mask.append(has_mwe_been_deleted(merged_item, is_ja, ja_tok))

    total = len(mask)
    deleted_count = sum(mask)
    zero_count = total - deleted_count

    if deleted_count == 0:
        avg_score = 0.0
    else:
        try:
            import transformers
            transformers.logging.set_verbosity_error()
            from bert_score import score as bert_score_fn
            p_masked = list(compress(predictions, mask))
            rc_masked = list(compress(refs_creative, mask))
            rm_masked = list(compress(refs_minimal, mask))
            _, _, f1_c = bert_score_fn(p_masked, rc_masked, model_type="bert-base-multilingual-cased")
            _, _, f1_m = bert_score_fn(p_masked, rm_masked, model_type="bert-base-multilingual-cased")
            best_scores = [max(float(f1_c[i]), float(f1_m[i])) for i in range(len(p_masked))]
            avg_score = 100.0 * sum(best_scores) / float(total)
        except ImportError:
            avg_score = None

    return {
        "total": total,
        "evaluated": deleted_count,
        "zero_score": zero_count,
        "bertscore": round(avg_score, 2) if avg_score is not None else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Local Par-PARSEME evaluator.")
    parser.add_argument("--gold_dir", type=Path, required=True, help="Directory with <LANG>/test.json")
    parser.add_argument("--pred_dir", type=Path, required=True, help="Directory with <LANG>/test.system.json")
    parser.add_argument("--split_name", type=str, default="eval", help="Label for this split in the summary")
    parser.add_argument("--out_md", type=Path, default=DEFAULT_OUTPUT, help="Output Markdown summary path")
    parser.add_argument("--append", action="store_true", help="Append to existing out_md instead of overwriting")
    args = parser.parse_args()

    schema = load_json(SCHEMA_PATH)
    langs = sorted(d.name for d in args.gold_dir.iterdir() if d.is_dir() and (d / "test.json").exists())

    ja_tok = get_ja_tokenizer() if "JA" in langs else None
    rows = []
    scores = []
    for lang in langs:
        gold_path = args.gold_dir / lang / "test.json"
        pred_path = args.pred_dir / lang / "test.system.json"
        is_ja = lang == "JA"
        res = evaluate_language(gold_path, pred_path, schema, is_ja=is_ja, ja_tok=ja_tok if is_ja else None)
        if res["bertscore"] is not None:
            scores.append(res["bertscore"])
        score_str = f"{res['bertscore']:.2f}" if res["bertscore"] is not None else "N/A (no bert_score)"
        rows.append(
            f"| {lang} | {res['total']} | {res['evaluated']} | {res['zero_score']} | {score_str} |"
        )

    macro_avg = sum(scores) / len(scores) if len(scores) == len(langs) and langs else None
    macro_str = f"{macro_avg:.2f}" if macro_avg is not None else "N/A"
    lines = [
        f"## {args.split_name} (Macro-Average BERTScore: {macro_str})",
        "",
        "| Language | Total | Evaluated (MWE Deleted) | Zero Score (MWE Kept) | f-BERTScore |",
        "|---|---:|---:|---:|---:|",
        *rows,
        f"| **Macro-Average ({len(langs)} langs)** | — | — | — | **{macro_str}** |",
        "",
    ]
    md_block = "\n".join(lines) + "\n"

    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    if args.append and args.out_md.exists():
        existing = args.out_md.read_text(encoding="utf-8")
        args.out_md.write_text(existing + md_block, encoding="utf-8")
    else:
        args.out_md.write_text("# Local Evaluation Summary\n\n" + md_block, encoding="utf-8")

    print(md_block)


if __name__ == "__main__":
    main()
