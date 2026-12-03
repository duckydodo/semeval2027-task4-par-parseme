#!/usr/bin/env python3
"""
Procedural data utilities for SemEval-2027 Task 4 (Par-PARSEME).
Loads raw JSON splits, strips Creative:/Minimal: prefixes, and builds
deterministic train/validation/zero-shot splits in data/processed/.
"""

import json
import random
from pathlib import Path
from typing import Any


RAW_ROOT = Path("data/raw/par-parseme")
PROCESSED_ROOT = Path("data/processed")

SEEN_TRAIN_LANGS = [
    "EL", "FA", "FR", "HE", "JA", "KA",
    "LV", "PL", "RO", "SL", "SV", "UK",
]
ZERO_SHOT_LANG = "PT"


def load_json(path: Path) -> list[dict[str, Any]]:
    """Load a UTF-8 JSON array file."""
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_json(data: list[dict[str, Any]], path: Path) -> None:
    """Save a list of dicts as formatted UTF-8 JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def save_jsonl(records: list[dict[str, Any]], path: Path) -> None:
    """Save a list of dicts as UTF-8 JSONL."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def parse_references(labels: list[str]) -> tuple[str | None, str | None, list[str]]:
    """
    Extract (minimal_ref, creative_ref, all_refs) from a record's label list,
    stripping 'Minimal: ' and 'Creative: ' prefixes.
    """
    minimal_ref = None
    creative_ref = None
    all_refs = []

    for lbl in labels:
        if lbl.startswith("Minimal:"):
            cleaned = lbl[len("Minimal:"):].strip()
            minimal_ref = cleaned or minimal_ref
            if cleaned:
                all_refs.append(cleaned)
        elif lbl.startswith("Creative:"):
            cleaned = lbl[len("Creative:"):].strip()
            creative_ref = cleaned or creative_ref
            if cleaned:
                all_refs.append(cleaned)
        else:
            cleaned = lbl.strip()
            if cleaned:
                all_refs.append(cleaned)

    return minimal_ref, creative_ref, all_refs


def to_unified_record(rec: dict[str, Any], lang: str) -> dict[str, Any]:
    """Convert a raw Par-PARSEME record into unified JSONL format."""
    minimal_ref, creative_ref, all_refs = parse_references(rec.get("label", []))
    return {
        "id": rec.get("source_sent_id", str(rec.get("id", ""))),
        "lang": lang,
        "raw_text": rec["raw_text"],
        "annotated_text": rec["text"],
        "mwe_type": rec.get("MWE_type", ""),
        "minimal_ref": minimal_ref,
        "creative_ref": creative_ref,
        "all_refs": all_refs,
    }


def make_blind_records(records: list[dict[str, Any]]) -> list[dict[str, str]]:
    """Extract blind input records (source_sent_id, raw_text)."""
    return [
        {
            "source_sent_id": rec["source_sent_id"],
            "raw_text": rec["raw_text"],
        }
        for rec in records
    ]


def build_splits(seed: int = 42, val_ratio: float = 0.15) -> dict[str, Any]:
    """
    Build deterministic splits in data/processed/:
    - train_full.jsonl: all 13 training languages (1,601 samples)
    - train_split.jsonl: 85% of the 12 seen languages
    - val_seen/<LANG>/test.json + test.blind.json: 15% of the 12 seen languages
    - val_zero_shot/<LANG>/test.json + test.blind.json: PT + trial/EN + trial/FR
    """
    rng = random.Random(seed)
    counts: dict[str, Any] = {
        "train_full": 0,
        "train_split": 0,
        "val_seen": {},
        "val_zero_shot": {},
    }

    train_full_records: list[dict[str, Any]] = []
    train_split_records: list[dict[str, Any]] = []

    # 1. Process 12 seen training languages (85/15 split per language)
    for lang in SEEN_TRAIN_LANGS:
        raw_records = load_json(RAW_ROOT / lang / "train.json")
        for rec in raw_records:
            train_full_records.append(to_unified_record(rec, lang))

        indices = list(range(len(raw_records)))
        rng.shuffle(indices)
        n_val = max(1, round(len(raw_records) * val_ratio))
        val_idx_set = set(indices[:n_val])

        val_recs = [raw_records[i] for i in range(len(raw_records)) if i in val_idx_set]
        trn_recs = [raw_records[i] for i in range(len(raw_records)) if i not in val_idx_set]

        for rec in trn_recs:
            train_split_records.append(to_unified_record(rec, lang))

        val_dir = PROCESSED_ROOT / "val_seen" / lang
        save_json(val_recs, val_dir / "test.json")
        save_json(make_blind_records(val_recs), val_dir / "test.blind.json")
        counts["val_seen"][lang] = len(val_recs)

    # 2. Process PT (zero-shot Romance proxy) -> add to train_full and val_zero_shot
    pt_records = load_json(RAW_ROOT / ZERO_SHOT_LANG / "train.json")
    for rec in pt_records:
        train_full_records.append(to_unified_record(rec, ZERO_SHOT_LANG))

    pt_dir = PROCESSED_ROOT / "val_zero_shot" / ZERO_SHOT_LANG
    save_json(pt_records, pt_dir / "test.json")
    save_json(make_blind_records(pt_records), pt_dir / "test.blind.json")
    counts["val_zero_shot"][ZERO_SHOT_LANG] = len(pt_records)

    # 3. Process trial/EN and trial/FR -> add to val_zero_shot
    for trial_lang in ["EN", "FR"]:
        trial_recs = load_json(RAW_ROOT / "trial" / trial_lang / "test.json")
        out_dir = PROCESSED_ROOT / "val_zero_shot" / f"trial_{trial_lang}"
        save_json(trial_recs, out_dir / "test.json")
        save_json(make_blind_records(trial_recs), out_dir / "test.blind.json")
        counts["val_zero_shot"][f"trial_{trial_lang}"] = len(trial_recs)

    # 4. Save unified JSONL files
    save_jsonl(train_full_records, PROCESSED_ROOT / "train_full.jsonl")
    save_jsonl(train_split_records, PROCESSED_ROOT / "train_split.jsonl")

    counts["train_full"] = len(train_full_records)
    counts["train_split"] = len(train_split_records)
    return counts


if __name__ == "__main__":
    summary = build_splits()
    print(json.dumps(summary, indent=2))
