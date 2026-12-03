#!/usr/bin/env python3
"""
Lightweight EDA summary for SemEval-2027 Task 4 (Par-PARSEME).
Parses official training and trial JSON files in data/raw/par-parseme/,
computes dataset statistics, and writes a Markdown report to outputs/eda_report.md.
"""

import json
import re
import statistics
from pathlib import Path


DATA_ROOT = Path("data/raw/par-parseme")
OUTPUT_PATH = Path("outputs/eda_report.md")
PREFIX_RE = re.compile(r"^(Creative|Minimal):\s*", re.IGNORECASE)


def strip_label_prefix(label_text: str) -> str:
    """Remove 'Creative: ' or 'Minimal: ' prefix from a reference paraphrase."""
    return PREFIX_RE.sub("", label_text).strip()


def compute_length_stats(texts: list[str]) -> dict[str, dict[str, float | int]]:
    """Compute min, median, max for character and whitespace-word lengths."""
    if not texts:
        return {
            "chars": {"min": 0, "median": 0, "max": 0},
            "words": {"min": 0, "median": 0, "max": 0},
        }
    char_lens = [len(t) for t in texts]
    word_lens = [len(t.split()) for t in texts]
    return {
        "chars": {
            "min": min(char_lens),
            "median": round(statistics.median(char_lens), 1),
            "max": max(char_lens),
        },
        "words": {
            "min": min(word_lens),
            "median": round(statistics.median(word_lens), 1),
            "max": max(word_lens),
        },
    }


def analyze_json_file(path: Path) -> dict:
    """Load a gold/train JSON file and extract counts, length stats, and ref counts."""
    with path.open("r", encoding="utf-8") as f:
        records = json.load(f)

    src_texts = [rec.get("raw_text", "") for rec in records]
    ref_texts = []
    ref_counts = []
    for rec in records:
        labels = rec.get("label", [])
        ref_counts.append(len(labels))
        for lbl in labels:
            ref_texts.append(strip_label_prefix(lbl))

    single_ref = sum(1 for c in ref_counts if c == 1)
    multi_ref = sum(1 for c in ref_counts if c > 1)
    zero_ref = sum(1 for c in ref_counts if c == 0)

    return {
        "num_samples": len(records),
        "num_refs": len(ref_texts),
        "src_stats": compute_length_stats(src_texts),
        "ref_stats": compute_length_stats(ref_texts),
        "single_ref": single_ref,
        "multi_ref": multi_ref,
        "zero_ref": zero_ref,
        "min_refs_per_sent": min(ref_counts) if ref_counts else 0,
        "max_refs_per_sent": max(ref_counts) if ref_counts else 0,
        "records": records,
    }


def format_stats_row(name: str, info: dict) -> str:
    """Format one Markdown table row for a language/split."""
    s = info["src_stats"]
    r = info["ref_stats"]
    return (
        f"| {name} | {info['num_samples']} | {info['num_refs']} | "
        f"{info['single_ref']} / {info['multi_ref']} | "
        f"{s['chars']['min']} / {s['chars']['median']} / {s['chars']['max']} | "
        f"{s['words']['min']} / {s['words']['median']} / {s['words']['max']} | "
        f"{r['chars']['min']} / {r['chars']['median']} / {r['chars']['max']} | "
        f"{r['words']['min']} / {r['words']['median']} / {r['words']['max']} |"
    )


def main() -> None:
    if not DATA_ROOT.exists():
        raise FileNotFoundError(f"Data directory not found: {DATA_ROOT}")

    # Discover 13 training language directories (excluding tools, trial, baseline-results)
    excluded = {"tools", "trial", "baseline-results"}
    train_langs = sorted(
        d.name for d in DATA_ROOT.iterdir()
        if d.is_dir() and d.name not in excluded and (d / "train.json").exists()
    )

    train_results = {}
    for lang in train_langs:
        train_results[lang] = analyze_json_file(DATA_ROOT / lang / "train.json")

    trial_files = [
        ("EN (trial/test)", DATA_ROOT / "trial" / "EN" / "test.json"),
        ("EN (trial/train)", DATA_ROOT / "trial" / "EN" / "train.json"),
        ("FR (trial/test)", DATA_ROOT / "trial" / "FR" / "test.json"),
        ("FR (trial/train)", DATA_ROOT / "trial" / "FR" / "train.json"),
    ]
    trial_results = {
        label: analyze_json_file(path)
        for label, path in trial_files
        if path.exists()
    }

    # Build Markdown report
    lines = [
        "# Par-PARSEME (SemEval-2027 Task 4) — Exploratory Data Analysis",
        "",
        "## 1. File Formats, Keys, and Delimiter Conventions",
        "",
        "- **Format**: UTF-8 JSON arrays of objects (`.json`), **not** TSV/CSV/CUPT.",
        "- **Gold / Training files** (`<LANG>/train.json`, `trial/<LANG>/test.json`, `trial/<LANG>/train.json`):",
        "  - Keys: `id` (number), `text` (tokenized sentence with MWE/idiom tokens wrapped in `[[...]]`), "
        "`source_sent_id` (string), `current_id` (string), `raw_text` (untokenized input sentence without `[[...]]`), "
        "`MWE_type` (string, e.g. `VID`, `NID`, `AdjID`; optional in some trial items), "
        "`label` (array of strings), `Comments` (array of strings).",
        "  - **Reference paraphrase convention**: Each string in `label` is prefixed with `Creative: ` or `Minimal: `.",
        "- **Blind input files** (`<LANG>/train.blind.json`, `trial/<LANG>/test.blind.json`):",
        "  - Array of objects with keys: `source_sent_id` (string), `raw_text` (string).",
        "- **System prediction files** (`test.system.json`):",
        "  - Array of objects with keys: `source_sent_id` (string), `prediction` (string).",
        "",
        "## 2. Dataset Counts & Length Distributions",
        "",
        f"Confirmed **{len(train_langs)} training languages**: {', '.join(train_langs)}.",
        "",
        "| Split / Language | Samples | Total Refs | Single / Multi Ref | Src Chars (min/med/max) | Src Words (min/med/max) | Ref Chars (min/med/max) | Ref Words (min/med/max) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]

    total_train_samples = 0
    total_train_refs = 0
    for lang in train_langs:
        info = train_results[lang]
        total_train_samples += info["num_samples"]
        total_train_refs += info["num_refs"]
        lines.append(format_stats_row(f"{lang} (train)", info))

    lines.append(f"| **Total Train ({len(train_langs)} langs)** | **{total_train_samples}** | **{total_train_refs}** | — | — | — | — | — |")

    for label, info in trial_results.items():
        lines.append(format_stats_row(label, info))

    # Reference count summary
    lines.extend([
        "",
        "## 3. Reference Paraphrases per Source Sentence",
        "",
        "- Across all training languages and trial splits, nearly every sentence has **2 references** (`Creative:` and `Minimal:`).",
    ])
    anomalies = [
        f"{name} (zero_ref={info['zero_ref']}, single_ref={info['single_ref']}, min={info['min_refs_per_sent']}, max={info['max_refs_per_sent']})"
        for name, info in {**train_results, **trial_results}.items()
        if info["single_ref"] > 0 or info["zero_ref"] > 0 or info["max_refs_per_sent"] != 2
    ]
    if anomalies:
        lines.append(f"- Splits with non-2 reference counts: {'; '.join(anomalies)}.")
    else:
        lines.append("- Every single sentence in both train and trial splits has exactly 2 references.")

    # Concrete examples
    en_ex = trial_results["EN (trial/test)"]["records"][0]
    fr_ex = train_results["FR"]["records"][1]

    lines.extend([
        "",
        "## 4. Concrete Input–Output Examples",
        "",
        "### Example 1: English Trial (`trial/EN/test.json`)",
        f"- **`source_sent_id`**: `{en_ex['source_sent_id']}`",
        f"- **Tokenized (`text`)**: `{en_ex['text']}`",
        f"- **Input (`raw_text`)**: {en_ex['raw_text']}",
        "- **Reference Paraphrases (`label`)**:",
    ])
    for lbl in en_ex["label"]:
        lines.append(f"  - {lbl}")

    lines.extend([
        "",
        "### Example 2: French Train (`FR/train.json`)",
        f"- **`source_sent_id`**: `{fr_ex['source_sent_id']}`",
        f"- **`MWE_type`**: `{fr_ex.get('MWE_type', 'N/A')}`",
        f"- **Tokenized (`text`)**: `{fr_ex['text']}`",
        f"- **Input (`raw_text`)**: {fr_ex['raw_text']}",
        "- **Reference Paraphrases (`label`)**:",
    ])
    for lbl in fr_ex["label"]:
        lines.append(f"  - {lbl}")

    report = "\n".join(lines) + "\n"
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
