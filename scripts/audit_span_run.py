#!/usr/bin/env python3
"""
CPU audit script for Span Zero-Shot vs. Span QLoRA predictions in
outputs/archive_runs/span_run/outputs/, inspecting JA, SV, trial_EN, and PT.
Writes a detailed Markdown report to outputs/span_audit.md.
"""

import json
from pathlib import Path

from eval_local import extract_mwe_tokens, has_mwe_been_deleted

SPAN_ROOT = Path("outputs/archive_runs/span_run/outputs")
ZS_ROOT = SPAN_ROOT / "preds_span_zero_shot"
QL_ROOT = SPAN_ROOT / "preds_span_qlora"
OUT_MD = Path("outputs/span_audit.md")


def load_json(path: Path) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_pred_map(path: Path) -> dict[str, str]:
    return {x["source_sent_id"]: x["prediction"] for x in load_json(path)}


def get_minimal_ref(item: dict) -> str:
    for lbl in item.get("label", []):
        if lbl.startswith("Minimal:"):
            return lbl[len("Minimal:"):].strip()
    return item.get("label", [""])[0]


def main() -> None:
    lines: list[str] = [
        "# Span Run Audit: Zero-Shot (4-beam) vs. Span-Supervised QLoRA",
        "",
        "## 1. Why `JA` Scores 0/19 Across All Runs (`has_mwe_been_deleted` Audit)",
        "",
        "- **Root cause in `scripts/eval_local.py`**: `evaluate_language(...)` leaves `ja_tok=None` when calling `has_mwe_been_deleted(merged_item, is_ja=True)`.",
        "- Because `ja_tok is None`, `has_mwe_been_deleted` falls back to whitespace `.split()` on `raw_text` and `prediction`.",
        "- In Japanese, `raw_text` has no spaces (so `raw_text.split()` produces **1 token** = the entire sentence), while `annotated_text` has spaces around `[[...]]` (so `extract_mwe_tokens` returns spaced sub-tokens like `['一点', '突破し']`).",
        "- Consequently, `orig_counts[tok] == 0` and `pred_counts[tok] == 0` for every MWE token `tok`, so `pred_counts[tok] < orig_counts[tok]` is **always `False`**—even when the MWE was genuinely paraphrased!",
        "- Note: Official `evaluate.py` requires `spacy.load('ja_core_news_sm')` (`is_JA=True`) to tokenize both `raw_text` and `prediction` before `SequenceMatcher`.",
        "",
        "### 5 `JA` Validation Examples",
        "",
    ]

    ja_gold = load_json(Path("data/processed/val_seen/JA/test.json"))
    ja_zs = load_pred_map(ZS_ROOT / "val_seen/JA/test.system.json")
    ja_ql = load_pred_map(QL_ROOT / "val_seen/JA/test.system.json")

    for i, item in enumerate(ja_gold[:5], 1):
        sid = item["source_sent_id"]
        zs_p = ja_zs.get(sid, "")
        ql_p = ja_ql.get(sid, "")
        mwe_toks = extract_mwe_tokens(item["text"], is_ja=True, ja_tok=None)
        del_zs = has_mwe_been_deleted({"text": item["text"], "raw_text": item["raw_text"], "prediction": zs_p}, is_ja=True)
        del_ql = has_mwe_been_deleted({"text": item["text"], "raw_text": item["raw_text"], "prediction": ql_p}, is_ja=True)
        lines.extend([
            f"#### JA-{i} (`{sid}`)",
            f"- **raw_text**: {item['raw_text']}",
            f"- **annotated_text**: `{item['text']}` (extracted `mwe_tokens`: `{mwe_toks}`)",
            f"- **minimal_ref**: {get_minimal_ref(item)}",
            f"- **Span Zero-Shot**: {zs_p} (`has_mwe_been_deleted={del_zs}`)",
            f"- **Span QLoRA**: {ql_p} (`has_mwe_been_deleted={del_ql}`)",
            "",
        ])

    # Section 2: SV (10 items) and trial_EN (3 items)
    lines.extend([
        "## 2. Germanic Regression Audit: `SV` (10 items) & `trial_EN` (3 items)",
        "",
    ])

    for lang, gold_path, sub in [
        ("SV", Path("data/processed/val_seen/SV/test.json"), "val_seen"),
        ("trial_EN", Path("data/processed/val_zero_shot/trial_EN/test.json"), "val_zero_shot"),
    ]:
        gold = load_json(gold_path)
        zs_map = load_pred_map(ZS_ROOT / sub / lang / "test.system.json")
        ql_map = load_pred_map(QL_ROOT / sub / lang / "test.system.json")

        zs_del_cnt = 0
        ql_del_cnt = 0
        rows_md = []
        for idx, item in enumerate(gold, 1):
            sid = item["source_sent_id"]
            zs_p = zs_map.get(sid, "")
            ql_p = ql_map.get(sid, "")
            d_zs = has_mwe_been_deleted({"text": item["text"], "raw_text": item["raw_text"], "prediction": zs_p}, is_ja=False)
            d_ql = has_mwe_been_deleted({"text": item["text"], "raw_text": item["raw_text"], "prediction": ql_p}, is_ja=False)
            zs_del_cnt += int(d_zs)
            ql_del_cnt += int(d_ql)
            rows_md.extend([
                f"#### {lang}-{idx} (`{sid}`)",
                f"- **annotated_text**: `{item['text']}`",
                f"- **minimal_ref**: {get_minimal_ref(item)}",
                f"- **Span Zero-Shot** (`deleted={d_zs}`): {zs_p}",
                f"- **Span QLoRA** (`deleted={d_ql}`): {ql_p}",
                "",
            ])

        lines.append(f"### `{lang}` Summary: Zero-Shot deleted `{zs_del_cnt}/{len(gold)}` vs. QLoRA deleted `{ql_del_cnt}/{len(gold)}`")
        lines.append("")
        lines.extend(rows_md)

    # Section 3: PT failure breakdown
    pt_gold = load_json(Path("data/processed/val_zero_shot/PT/test.json"))
    pt_ql = load_pred_map(QL_ROOT / "val_zero_shot/PT/test.system.json")
    pt_zs = load_pred_map(ZS_ROOT / "val_zero_shot/PT/test.system.json")

    def pt_stats(pred_map: dict[str, str]) -> tuple[int, int, int, int]:
        deleted = exact_copy = wrong_span = 0
        for item in pt_gold:
            sid = item["source_sent_id"]
            pred = pred_map.get(sid, "")
            raw = item["raw_text"]
            if has_mwe_been_deleted({"text": item["text"], "raw_text": raw, "prediction": pred}, is_ja=False):
                deleted += 1
            elif pred.strip() == raw.strip():
                exact_copy += 1
            else:
                wrong_span += 1
        return len(pt_gold), deleted, exact_copy, wrong_span

    tot, zs_d, zs_c, zs_w = pt_stats(pt_zs)
    _, ql_d, ql_c, ql_w = pt_stats(pt_ql)

    lines.extend([
        "## 3. `PT` Zero-Score Breakdown (`val_zero_shot`, 148 items)",
        "",
        "| Model | Total | MWE Deleted | Zero-Score Total | Exact Copy (`pred == raw_text`) | Wrong Span / MWE Survived |",
        "|---|---:|---:|---:|---:|---:|",
        f"| Span Zero-Shot (4-beam) | {tot} | {zs_d} | {tot - zs_d} | {zs_c} | {zs_w} |",
        f"| Span QLoRA (4-beam) | {tot} | {ql_d} | {tot - ql_d} | {ql_c} | {ql_w} |",
        "",
    ])

    report = "\n".join(lines) + "\n"
    OUT_MD.parent.mkdir(parents=True, exist_ok=True)
    OUT_MD.write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
