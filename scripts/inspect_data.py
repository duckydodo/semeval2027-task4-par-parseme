#!/usr/bin/env python3
"""Quick inspection script for SemEval-2027 Task 4 (Par-PARSEME) data files."""

import csv
import json
import sys
from pathlib import Path


def inspect_cupt(path: Path, sample_n: int = 3) -> None:
    lines = path.read_text(encoding="utf-8").splitlines()
    columns = []
    sentences = []
    curr_meta, curr_tokens = [], []

    for line in lines:
        if line.startswith("# global.columns ="):
            columns = line.split("=", 1)[1].strip().split()
        elif line.startswith("#"):
            curr_meta.append(line)
        elif not line.strip():
            if curr_tokens:
                sentences.append((curr_meta, curr_tokens))
                curr_meta, curr_tokens = [], []
        else:
            curr_tokens.append(line.split("\t"))
    if curr_tokens:
        sentences.append((curr_meta, curr_tokens))

    print(f"Format: CUPT | Columns ({len(columns)}): {columns}")
    print(f"Total sentences: {len(sentences)}\n")

    mwe_col = columns.index("PARSEME:MWE") if "PARSEME:MWE" in columns else -1
    for idx, (meta, tokens) in enumerate(sentences[:sample_n], 1):
        print(f"--- Sample {idx} ---")
        for m in meta:
            print(m)
        if mwe_col != -1:
            mwe_toks = [f"{t[1]}({t[mwe_col]})" for t in tokens if t[mwe_col] != "*"]
            print(f"Annotated MWE tokens: {', '.join(mwe_toks) or 'None'}")
        print(f"Token count: {len(tokens)}\n")


def inspect_tabular(path: Path, delimiter: str, sample_n: int = 3) -> None:
    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter=delimiter)
        rows = list(reader)
        print(f"Format: {'TSV' if delimiter == '\t' else 'CSV'} | Columns: {reader.fieldnames}")
        print(f"Total rows: {len(rows)}\n")
        for idx, row in enumerate(rows[:sample_n], 1):
            print(f"--- Sample {idx} ---")
            for k, v in row.items():
                print(f"  {k}: {v}")
            print()


def inspect_json(path: Path, is_jsonl: bool, sample_n: int = 3) -> None:
    text = path.read_text(encoding="utf-8").strip()
    records = [json.loads(line) for line in text.splitlines() if line.strip()] if is_jsonl else json.loads(text)
    if isinstance(records, dict):
        print(f"Top-level JSON keys: {list(records.keys())}")
        return
    print(f"Format: {'JSONL' if is_jsonl else 'JSON'} | Total records: {len(records)}\n")
    for idx, rec in enumerate(records[:sample_n], 1):
        print(f"--- Sample {idx} ---")
        print(json.dumps(rec, indent=2, ensure_ascii=False))
        print()


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: python scripts/inspect_data.py <path_to_data_file>")
        sys.exit(1)

    path = Path(sys.argv[1])
    if not path.exists():
        print(f"File not found: {path}")
        sys.exit(1)

    print(f"Inspecting: {path} ({path.stat().st_size / 1024:.1f} KB)")
    suffix = path.suffix.lower()
    if suffix == ".cupt":
        inspect_cupt(path)
    elif suffix == ".tsv":
        inspect_tabular(path, "\t")
    elif suffix == ".csv":
        inspect_tabular(path, ",")
    elif suffix == ".jsonl":
        inspect_json(path, is_jsonl=True)
    elif suffix == ".json":
        inspect_json(path, is_jsonl=False)
    else:
        print("Unknown extension. First 15 lines:")
        print("\n".join(path.read_text(encoding="utf-8").splitlines()[:15]))


if __name__ == "__main__":
    main()
