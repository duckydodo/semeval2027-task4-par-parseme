#!/usr/bin/env python3
"""
Batch inference script for SemEval-2027 Task 4 (Par-PARSEME).
Supports zero_shot, few_shot, and lora modes using 4-bit NF4 quantization
and deterministic decoding (do_sample=False, max_new_tokens=128).
"""

import argparse
import json
from pathlib import Path
from typing import Any

import torch
import transformers
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from src.prompts import (
    build_chat_messages,
    clean_prediction,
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


def generate_batch(
    model: Any,
    tokenizer: Any,
    raw_texts: list[str],
    few_shot_examples: list[dict[str, str]] | None = None,
    max_new_tokens: int = 128,
) -> list[str]:
    """Run deterministic generation on a batch of raw_text inputs."""
    prompts = [
        format_chat_prompt(
            tokenizer,
            build_chat_messages(text, few_shot_examples=few_shot_examples),
            add_generation_prompt=True,
        )
        for text in raw_texts
    ]

    inputs = tokenizer(prompts, return_tensors="pt", padding=True).to(model.device)
    input_len = inputs["input_ids"].shape[1]

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )

    predictions: list[str] = []
    for i, raw_text in enumerate(raw_texts):
        gen_ids = outputs[i][input_len:]
        decoded = tokenizer.decode(gen_ids, skip_special_tokens=True)
        predictions.append(clean_prediction(decoded, raw_text))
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
    return parser.parse_args()


if __name__ == "__main__":
    run_inference(parse_args())
