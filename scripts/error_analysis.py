#!/usr/bin/env python3
"""
Error analysis comparing Qwen2.5 QLoRA vs. Qwen3 QLoRA on PT, JA, LV, SV, HE.
Counts exact verbatim copies vs. partial paraphrases where MWE tokens survived
has_mwe_been_deleted, and writes 5 concrete failure examples to outputs/error_analysis.md.
"""

import json
from pathlib import Path

from eval_local import has_mwe_been_deleted

TARGET_LANGS = [
    ("PT", Path("data/processed/val_zero_shot/PT/test.json")),
    ("JA", Path("data/processed/val_seen/JA/test.json")),
    ("LV", Path("data/processed/val_seen/LV/test.json")),
    ("SV", Path("data/processed/val_seen/SV/test.json")),
    ("HE", Path("data/processed/val_seen/HE/test.json")),
]

QWEN25_ROOT = Path("outputs/archive_runs/qwen25/outputs/preds_qlora")
QWEN3_ROOT = Path("outputs/archive_runs/qwen3/outputs/preds_qwen3_qlora")
OUT_MD = Path("outputs/error_analysis.md")


def load_pred_map(pred_path: Path) -> dict[str, str]:
    if not pred_path.exists():
        return {}
    data = json.loads(pred_path.read_text(encoding="utf-8"))
    return {item["source_sent_id"]: item["prediction"] for item in data}


def analyze_split(lang: str, gold_path: Path, pred_map: dict[str, str]) -> dict:
    gold = json.loads(gold_path.read_text(encoding="utf-8"))
    is_ja = lang == "JA"
    total = len(gold)
    deleted = 0
    exact_copy = 0
    partial_survived = 0
    failures = []

    for item in gold:
        sid = item["source_sent_id"]
        pred = pred_map.get(sid, "")
        raw_text = item["raw_text"]
        ok = has_mwe_been_deleted(
            {"text": item["text"], "raw_text": raw_text, "prediction": pred},
            is_ja=is_ja,
        )
        if ok:
            deleted += 1
        else:
            if pred.strip() == raw_text.strip():
                exact_copy += 1
            else:
                partial_survived += 1
            minimal_ref = next(
                (l[len("Minimal:"):].strip() for l in item.get("label", []) if l.startswith("Minimal:")),
                "",
            )
            failures.append({
                "lang": lang,
                "raw_text": raw_text,
                "annotated_text": item["text"],
                "minimal_ref": minimal_ref,
                "pred": pred,
                "is_copy": pred.strip() == raw_text.strip(),
            })

    return {
        "total": total,
        "deleted": deleted,
        "zero_total": total - deleted,
        "exact_copy": exact_copy,
        "partial_survived": partial_survived,
        "failures": failures,
    }


def main() -> None:
    lines = [
        "# Error Analysis: Qwen2.5-7B QLoRA vs. Qwen3-8B QLoRA",
        "",
        "| Lang | Model | Total | MWE Deleted | Zero-Score Total | Exact Copy (`pred == raw_text`) | Partial (MWE Survived) |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]

    sample_failures = []
    for lang, gold_path in TARGET_LANGS:
        split_sub = "val_zero_shot" if lang == "PT" else "val_seen"
        q25_map = load_pred_map(QWEN25_ROOT / split_sub / lang / "test.system.json")
        q3_map = load_pred_map(QWEN3_ROOT / split_sub / lang / "test.system.json")

        r25 = analyze_split(lang, gold_path, q25_map)
        r3 = analyze_split(lang, gold_path, q3_map)

        lines.append(
            f"| {lang} | Qwen2.5-7B QLoRA | {r25['total']} | {r25['deleted']} | {r25['zero_total']} | {r25['exact_copy']} | {r25['partial_survived']} |"
        )
        lines.append(
            f"| {lang} | Qwen3-8B QLoRA | {r3['total']} | {r3['deleted']} | {r3['zero_total']} | {r3['exact_copy']} | {r3['partial_survived']} |"
        )

        if r25["failures"] and len(sample_failures) < 5:
            sample_failures.append(r25["failures"][0])

    lines.extend(["", "## 5 Concrete Qwen2.5-7B QLoRA Failure Examples", ""])
    for i, ex in enumerate(sample_failures[:5], 1):
        kind = "Exact Copy" if ex["is_copy"] else "Partial (MWE Survived)"
        lines.extend([
            f"### {i}. [{ex['lang']}] ({kind})",
            f"- **raw_text**: {ex['raw_text']}",
            f"- **annotated_text**: `{ex['annotated_text']}`",
            f"- **minimal_ref**: {ex['minimal_ref']}",
            f"- **qwen25_pred**: {ex['pred']}",
            "",
        ])

    report = "\n".join(lines) + "\n"
    OUT_MD.parent.mkdir(parents=True, exist_ok=True)
    OUT_MD.write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
