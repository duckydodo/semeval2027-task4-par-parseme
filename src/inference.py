#!/usr/bin/env python3
"""
Batch inference script for SemEval-2027 Task 4 (Par-PARSEME).
Supports zero_shot, few_shot, and lora modes using 4-bit NF4 quantization
and deterministic decoding (do_sample=False, max_new_tokens=128).
"""

import argparse
import difflib
import json
from pathlib import Path
from typing import Any

import torch
import transformers
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from src.prompts import (
    SPAN_SYSTEM_PROMPT,
    SYSTEM_PROMPT,
    build_chat_messages,
    clean_prediction,
    extract_span_and_paraphrase,
    format_chat_prompt,
    select_few_shot_examples,
)

transformers.logging.set_verbosity_error()


def load_model_and_tokenizer(
    model_name: str,
    adapter_path: Path | None = None,
) -> tuple[Any, Any]:
    """Load 4-bit NF4 quantized base model, optional LoRA adapter, and tokenizer."""
    compute_dtype = (
        torch.bfloat16
        if torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8
        else torch.float16
    )
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_use_double_quant=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(model_name, padding_side="left")
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=bnb_config,
        dtype=compute_dtype,
        device_map={"": 0} if torch.cuda.is_available() else "auto",
    )

    if adapter_path is not None:
        model = PeftModel.from_pretrained(model, str(adapter_path))

    model.eval()
    return model, tokenizer


def _is_valid_candidate(idiom: str, para: str, raw_text: str) -> bool:
    """Return True if candidate is non-copy and deletes the detected idiom."""
    if para.strip() == raw_text.strip():
        return False
    if idiom:
        para_l = para.lower()
        long_toks = [t for t in idiom.lower().split() if len(t) >= 3]
        if idiom.lower() in para_l or (long_toks and all(t in para_l for t in long_toks)):
            return False
    return True


def _edit_locality_loss(raw_text: str, pred: str) -> float:
    """Lower is better: SequenceMatcher ratio closest to 0.82, penalizing length outliers."""
    sim = difflib.SequenceMatcher(None, raw_text, pred).ratio()
    len_ratio = len(pred) / max(len(raw_text), 1)
    penalty = 10.0 if (len_ratio < 0.65 or len_ratio > 1.45) else 0.0
    return abs(sim - 0.82) + penalty


def generate_batch(
    model: Any,
    tokenizer: Any,
    raw_texts: list[str],
    few_shot_examples: list[dict[str, str]] | None = None,
    max_new_tokens: int = 256,
    span_mode: bool = False,
    num_candidates: int = 1,
    diverse_sampling: bool = False,
) -> list[str]:
    """Run generation on a batch of raw_text inputs with optional diverse reranking."""
    sys_prompt = SPAN_SYSTEM_PROMPT if span_mode else SYSTEM_PROMPT
    prompts = [
        format_chat_prompt(
            tokenizer,
            build_chat_messages(text, few_shot_examples=few_shot_examples, system_prompt=sys_prompt),
            add_generation_prompt=True,
        )
        for text in raw_texts
    ]

    inputs = tokenizer(prompts, return_tensors="pt", padding=True).to(model.device)
    input_len = inputs["input_ids"].shape[1]

    cands_per_item: list[list[tuple[str, str]]] = [[] for _ in raw_texts]

    def _decode_and_append(outputs: Any, k_per_item: int) -> None:
        for i, raw_text in enumerate(raw_texts):
            for k in range(k_per_item):
                gen_ids = outputs[i * k_per_item + k][input_len:]
                decoded = tokenizer.decode(gen_ids, skip_special_tokens=True)
                if span_mode:
                    cands_per_item[i].append(extract_span_and_paraphrase(decoded, raw_text))
                else:
                    cands_per_item[i].append(("", clean_prediction(decoded, raw_text)))

    with torch.no_grad():
        if diverse_sampling and num_candidates > 1:
            greedy_out = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
            _decode_and_append(greedy_out, 1)

            sampled_out = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=0.75,
                top_p=0.9,
                num_return_sequences=num_candidates - 1,
                pad_token_id=tokenizer.pad_token_id,
            )
            _decode_and_append(sampled_out, num_candidates - 1)
        else:
            gen_kwargs: dict[str, Any] = {
                "max_new_tokens": max_new_tokens,
                "do_sample": False,
                "pad_token_id": tokenizer.pad_token_id,
            }
            if num_candidates > 1:
                gen_kwargs["num_beams"] = num_candidates
                gen_kwargs["num_return_sequences"] = num_candidates
                gen_kwargs["length_penalty"] = 1.0
            outputs = model.generate(**inputs, **gen_kwargs)
            _decode_and_append(outputs, num_candidates)

    predictions: list[str] = []
    for i, raw_text in enumerate(raw_texts):
        cands = cands_per_item[i]
        valid = [para for idiom, para in cands if _is_valid_candidate(idiom, para, raw_text)]
        if valid:
            if diverse_sampling:
                chosen = min(valid, key=lambda p: _edit_locality_loss(raw_text, p))
            else:
                chosen = valid[0]
        else:
            chosen = cands[0][1]
        predictions.append(chosen)
    return predictions


def run_inference(args: argparse.Namespace) -> None:
    """Run inference over all language subdirectories in split_dir."""
    if args.mode == "lora" and args.adapter_path is None:
        raise ValueError("--adapter_path is required when --mode lora")

    few_shot_examples = None
    if args.mode == "few_shot":
        few_shot_examples = select_few_shot_examples()

    adapter = args.adapter_path if args.mode == "lora" else None
    model, tokenizer = load_model_and_tokenizer(args.model_name, adapter_path=adapter)

    lang_dirs = sorted(
        d for d in args.split_dir.iterdir()
        if d.is_dir() and (d / "test.blind.json").exists()
    )

    for lang_dir in lang_dirs:
        blind_path = lang_dir / "test.blind.json"
        with blind_path.open("r", encoding="utf-8") as f:
            records = json.load(f)

        all_preds: list[dict[str, str]] = []
        for start in range(0, len(records), args.batch_size):
            batch = records[start : start + args.batch_size]
            raw_texts = [item["raw_text"] for item in batch]
            preds = generate_batch(
                model,
                tokenizer,
                raw_texts,
                few_shot_examples=few_shot_examples,
                max_new_tokens=args.max_new_tokens,
                span_mode=args.span_mode,
                num_candidates=args.num_candidates,
                diverse_sampling=args.diverse_sampling,
            )
            for item, pred in zip(batch, preds):
                all_preds.append({
                    "source_sent_id": item["source_sent_id"],
                    "prediction": pred,
                })

        out_path = args.output_dir / lang_dir.name / "test.system.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(all_preds, f, ensure_ascii=False, indent=2)
        print(f"Wrote {len(all_preds)} predictions to {out_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Par-PARSEME 4-bit LLM inference")
    parser.add_argument("--model_name", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--split_dir", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument(
        "--mode",
        type=str,
        choices=["zero_shot", "few_shot", "lora"],
        default="zero_shot",
    )
    parser.add_argument("--adapter_path", type=Path, default=None)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--max_new_tokens", type=int, default=256)
    parser.add_argument("--span_mode", action="store_true")
    parser.add_argument("--num_candidates", type=int, default=1)
    parser.add_argument("--diverse_sampling", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    run_inference(parse_args())
