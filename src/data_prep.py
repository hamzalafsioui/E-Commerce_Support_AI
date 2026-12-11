from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from datasets import Dataset, DatasetDict, load_dataset
from sklearn.model_selection import train_test_split
from transformers import AutoTokenizer

from src.config import (
    DATASET_NAME,
    HF_CACHE_DIR,
    MODEL_NAME,
    PLOTS_DIR,
    PROCESSED_DATA_DIR,
    RAW_DATA_DIR,
    REPORTS_DIR,
    SEED,
    SYSTEM_PROMPT,
    TEST_RATIO,
    TRAIN_RATIO,
    VAL_RATIO,
)

# Regex patterns compiled once for text auditing & cleaning
CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\u200b-\u200f\ufeff]")
MULTI_SPACE_RE = re.compile(r"[ \t]+")
MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
PLACEHOLDER_RE = re.compile(r"\{\{[^}]+\}\}")


def ensure_output_dirs() -> None:
    """Create processed data & reports &  plots directories if missing"""

    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)


def load_bitext_dataset() -> pd.DataFrame:
    """Load the Bitext Customer Support dataset and ensure data/raw/bitext_raw.parquet exists."""

    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    raw_parquet = RAW_DATA_DIR / "bitext_raw.parquet"
    if raw_parquet.exists():
        ds = Dataset.from_parquet(str(raw_parquet))
        return ds.to_pandas()

    ds = load_dataset(DATASET_NAME, split="train", cache_dir=str(HF_CACHE_DIR))
    ds.to_parquet(str(raw_parquet))
    return ds.to_pandas()


def explore_dataset(df: pd.DataFrame) -> dict[str, Any]:
    """Summarize dataset schema & categories & intents & text lengths"""

    category_counts = df["category"].value_counts().to_dict()
    intent_counts = df["intent"].value_counts().to_dict()

    # Cross-tabulate category -> number of distinct intents
    intents_per_category = (
        df.groupby("category")["intent"].nunique().sort_values(ascending=False).to_dict()
    )

    flags_counts = df["flags"].value_counts().head(15).to_dict() if "flags" in df.columns else {}

    summary: dict[str, Any] = {
        "num_rows": int(len(df)),
        "columns": list(df.columns),
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "num_categories": int(df["category"].nunique()),
        "num_intents": int(df["intent"].nunique()),
        "category_counts": {str(k): int(v) for k, v in category_counts.items()},
        "intent_counts": {str(k): int(v) for k, v in intent_counts.items()},
        "intents_per_category": {str(k): int(v) for k, v in intents_per_category.items()},
        "top_flags": {str(k): int(v) for k, v in flags_counts.items()},
        "instruction_char_len": _describe_series(df["instruction"].fillna("").str.len()),
        "response_char_len": _describe_series(df["response"].fillna("").str.len()),
        "sample_rows": df.head(3).to_dict(orient="records"),
    }
    return summary


def audit_data_quality(df: pd.DataFrame) -> dict[str, Any]:
    """Check missing values & empty strings & duplicates & placeholders & inconsistencies"""

    null_counts = {col: int(df[col].isna().sum()) for col in df.columns}
    empty_counts = {
        col: int((df[col].astype(str).str.strip() == "").sum())
        for col in df.select_dtypes(include=["object", "string"]).columns
    }

    exact_row_duplicates = int(df.duplicated().sum())
    dup_instruction_response = int(df.duplicated(subset=["instruction", "response"]).sum())
    dup_instruction_only = int(df.duplicated(subset=["instruction"]).sum())
    dup_response_only = int(df.duplicated(subset=["response"]).sum())

    # Check instructions that map to multiple distinct intents or categories
    instr_intent_nunique = df.groupby("instruction")["intent"].nunique()
    conflicting_intent_instructions = int((instr_intent_nunique > 1).sum())

    # Check control / special characters and irregular whitespace
    instr_control_chars = int(df["instruction"].fillna("").str.contains(CONTROL_CHARS_RE).sum())
    resp_control_chars = int(df["response"].fillna("").str.contains(CONTROL_CHARS_RE).sum())
    instr_multi_spaces = int(df["instruction"].fillna("").str.contains(r"  +|\t").sum())
    resp_multi_spaces = int(df["response"].fillna("").str.contains(r"  +|\t").sum())
    instr_leading_trailing = int(
        (df["instruction"].fillna("") != df["instruction"].fillna("").str.strip()).sum()
    )
    resp_leading_trailing = int(
        (df["response"].fillna("") != df["response"].fillna("").str.strip()).sum()
    )

    # Check template placeholders (e.g. {{Order Number}})
    all_placeholders: dict[str, int] = {}
    for text in pd.concat([df["instruction"].fillna(""), df["response"].fillna("")]):
        for match in PLACEHOLDER_RE.findall(text):
            all_placeholders[match] = all_placeholders.get(match, 0) + 1

    sorted_placeholders = dict(
        sorted(all_placeholders.items(), key=lambda item: item[1], reverse=True)
    )

    return {
        "null_counts": null_counts,
        "empty_or_whitespace_counts": empty_counts,
        "exact_row_duplicates": exact_row_duplicates,
        "duplicate_instruction_response_pairs": dup_instruction_response,
        "duplicate_instructions": dup_instruction_only,
        "duplicate_responses": dup_response_only,
        "instructions_with_multiple_intents": conflicting_intent_instructions,
        "control_chars": {
            "instruction": instr_control_chars,
            "response": resp_control_chars,
        },
        "multiple_spaces_or_tabs": {
            "instruction": instr_multi_spaces,
            "response": resp_multi_spaces,
        },
        "leading_or_trailing_whitespace": {
            "instruction": instr_leading_trailing,
            "response": resp_leading_trailing,
        },
        "num_unique_placeholders": len(sorted_placeholders),
        "top_placeholders": dict(list(sorted_placeholders.items())[:20]),
    }


def clean_text(text: str) -> str:
    """Normalize Unicode & remove control characters & collapse redundant whitespace"""

    if not isinstance(text, str):
        return ""
    
    # Normalize Unicode compatibility characters to standard NFC form
    cleaned = unicodedata.normalize("NFC", text)

    # Remove invisible control/zero-width characters
    cleaned = CONTROL_CHARS_RE.sub("", cleaned)

    # Normalize Windows/old Mac line endings to Unix LF
    cleaned = cleaned.replace("\r\n", "\n").replace("\r", "\n")

    # Collapse repeated spaces/tabs on each line while preserving intentional line breaks
    lines = [MULTI_SPACE_RE.sub(" ", line).strip() for line in cleaned.split("\n")]
    cleaned = "\n".join(lines)

    # Collapse 3+ consecutive newlines to at most 2 (paragraph break)
    cleaned = MULTI_NEWLINE_RE.sub("\n\n", cleaned)

    return cleaned.strip()


def clean_dataset(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Apply text cleaning and deduplication to the Bitext dataframe"""

    cleaned_df = df.copy()
    raw_rows = len(cleaned_df)

    # Drop rows with missing instruction response & category || intent
    cleaned_df = cleaned_df.dropna(subset=["instruction", "response", "category", "intent"])

    cleaned_df["category"] = cleaned_df["category"].astype(str).str.strip()
    cleaned_df["intent"] = cleaned_df["intent"].astype(str).str.strip()

    orig_instr = cleaned_df["instruction"].astype(str)
    orig_resp = cleaned_df["response"].astype(str)

    cleaned_df["instruction"] = orig_instr.map(clean_text)
    cleaned_df["response"] = orig_resp.map(clean_text)

    modified_instructions = int((orig_instr != cleaned_df["instruction"]).sum())
    modified_responses = int((orig_resp != cleaned_df["response"]).sum())

    # Remove any rows that became empty after cleaning
    non_empty_mask = (cleaned_df["instruction"] != "") & (cleaned_df["response"] != "")
    empty_dropped = int((~non_empty_mask).sum())
    cleaned_df = cleaned_df[non_empty_mask]

    # Drop exact duplicate (instruction, response, intent) rows if any
    before_dedup = len(cleaned_df)
    cleaned_df = cleaned_df.drop_duplicates(subset=["instruction", "response", "intent"]).reset_index(
        drop=True
    )
    duplicates_dropped = before_dedup - len(cleaned_df)

    stats = {
        "rows_before_cleaning": int(raw_rows),
        "rows_after_cleaning": int(len(cleaned_df)),
        "empty_or_null_dropped": int(raw_rows - before_dedup),
        "duplicates_dropped": int(duplicates_dropped),
        "instructions_modified_by_cleaning": modified_instructions,
        "responses_modified_by_cleaning": modified_responses,
    }
    return cleaned_df, stats


def build_messages(instruction: str, response: str, system_prompt: str = SYSTEM_PROMPT) -> list[dict[str, str]]:
    """Build a System / User / Assistant conversation list"""
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": instruction},
        {"role": "assistant", "content": response},
    ]


def format_and_analyze_tokens(
    df: pd.DataFrame, model_name: str = MODEL_NAME
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Format conversations with apply_chat_template() & analyze Qwen tokenizer counts """

    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        cache_dir=str(HF_CACHE_DIR),
        local_files_only=HF_CACHE_DIR.exists(),
        trust_remote_code=False,
    )

    tokenizer_info = {
        "model_name": model_name,
        "tokenizer_class": tokenizer.__class__.__name__,
        "vocab_size": int(tokenizer.vocab_size),
        "len_tokenizer": int(len(tokenizer)),
        "model_max_length": int(tokenizer.model_max_length),
        "pad_token": tokenizer.pad_token,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token": tokenizer.eos_token,
        "eos_token_id": tokenizer.eos_token_id,
        "bos_token": tokenizer.bos_token,
        "bos_token_id": tokenizer.bos_token_id,
        "all_special_tokens": list(tokenizer.all_special_tokens),
        "special_tokens_map": dict(tokenizer.special_tokens_map),
    }

    formatted_df = df.copy()
    formatted_df["messages"] = [
        build_messages(instr, resp)
        for instr, resp in zip(formatted_df["instruction"], formatted_df["response"])
    ]

    # Apply official Qwen2.5 ChatML template 
    formatted_df["text"] = [
        tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
        for msgs in formatted_df["messages"]
    ]

    # Batch tokenize for accurate and fast token counts (Task 9)
    instr_enc = tokenizer(
        formatted_df["instruction"].tolist(), add_special_tokens=False, truncation=False
    )["input_ids"]
    resp_enc = tokenizer(
        formatted_df["response"].tolist(), add_special_tokens=False, truncation=False
    )["input_ids"]
    conv_enc = tokenizer(
        formatted_df["text"].tolist(), add_special_tokens=False, truncation=False
    )["input_ids"]

    formatted_df["instruction_tokens"] = [len(ids) for ids in instr_enc]
    formatted_df["response_tokens"] = [len(ids) for ids in resp_enc]
    formatted_df["total_tokens"] = [len(ids) for ids in conv_enc]

    token_stats = {
        "tokenizer_info": tokenizer_info,
        "instruction_tokens": _describe_series(formatted_df["instruction_tokens"]),
        "response_tokens": _describe_series(formatted_df["response_tokens"]),
        "total_conversation_tokens": _describe_series(formatted_df["total_tokens"]),
        "conversations_under_256_tokens": int((formatted_df["total_tokens"] <= 256).sum()),
        "conversations_under_512_tokens": int((formatted_df["total_tokens"] <= 512).sum()),
        "conversations_under_1024_tokens": int((formatted_df["total_tokens"] <= 1024).sum()),
        "sample_formatted_text": formatted_df["text"].iloc[0],
    }
    return formatted_df, token_stats


def split_dataset(
    df: pd.DataFrame,
    train_ratio: float = TRAIN_RATIO,
    val_ratio: float = VAL_RATIO,
    test_ratio: float = TEST_RATIO,
    seed: int = SEED,
) -> tuple[DatasetDict, dict[str, Any]]:
    """Create stratified 80/10/10 Train / Validation / Test splits """

    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0):
        raise ValueError("Split ratios must sum to 1.0")

    train_df, temp_df = train_test_split(
        df,
        test_size=(val_ratio + test_ratio),
        random_state=seed,
        stratify=df["intent"],
    )
    relative_test_ratio = test_ratio / (val_ratio + test_ratio)
    val_df, test_df = train_test_split(
        temp_df,
        test_size=relative_test_ratio,
        random_state=seed,
        stratify=temp_df["intent"],
    )

    train_df = train_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    dataset_dict = DatasetDict(
        {
            "train": Dataset.from_pandas(train_df, preserve_index=False),
            "validation": Dataset.from_pandas(val_df, preserve_index=False),
            "test": Dataset.from_pandas(test_df, preserve_index=False),
        }
    )

    split_summary = {
        "seed": seed,
        "train_rows": int(len(train_df)),
        "validation_rows": int(len(val_df)),
        "test_rows": int(len(test_df)),
        "train_pct": round(len(train_df) / len(df) * 100, 2),
        "validation_pct": round(len(val_df) / len(df) * 100, 2),
        "test_pct": round(len(test_df) / len(df) * 100, 2),
        "train_intents": int(train_df["intent"].nunique()),
        "validation_intents": int(val_df["intent"].nunique()),
        "test_intents": int(test_df["intent"].nunique()),
    }
    return dataset_dict, split_summary


def save_splits(dataset_dict: DatasetDict, output_dir: Path = PROCESSED_DATA_DIR) -> None:
    """Save DatasetDict to Arrow format and JSONL splits for local & Colab compatibility"""

    output_dir.mkdir(parents=True, exist_ok=True)
    hf_dir = output_dir / "bitext_qwen_chat_hf"
    dataset_dict.save_to_disk(str(hf_dir))

    for split_name, ds in dataset_dict.items():
        jsonl_path = output_dir / f"{split_name}.jsonl"
        ds.to_json(str(jsonl_path), force_ascii=False)


def generate_eda_plots(df: pd.DataFrame, plots_dir: Path = PLOTS_DIR) -> None:
    """Generate and save exploratory charts for categories & intents & token lengths"""

    plt.style.use("seaborn-v0_8-whitegrid")

    # 1) Category distribution
    fig, ax = plt.subplots(figsize=(10, 5))
    cat_counts = df["category"].value_counts().sort_values(ascending=True)
    cat_counts.plot(kind="barh", ax=ax, color="#2563eb")
    ax.set_title("Bitext Dataset | Samples per Category")
    ax.set_xlabel("Number of Conversations")
    ax.set_ylabel("Category")
    plt.tight_layout()
    fig.savefig(plots_dir / "category_distribution.png", dpi=150)
    plt.close(fig)

    # 2) Intent distribution (all 27 intents)
    fig, ax = plt.subplots(figsize=(11, 8))
    intent_counts = df["intent"].value_counts().sort_values(ascending=True)
    intent_counts.plot(kind="barh", ax=ax, color="#0d9488")
    ax.set_title("Bitext Dataset | Samples per Intent")
    ax.set_xlabel("Number of Conversations")
    ax.set_ylabel("Intent")
    plt.tight_layout()
    fig.savefig(plots_dir / "intent_distribution.png", dpi=150)
    plt.close(fig)

    # 3) Token length distributions (instruction, response, full ChatML conversation)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    cols = [
        ("instruction_tokens", "User Instruction Tokens", "#2563eb"),
        ("response_tokens", "Assistant Response Tokens", "#16a34a"),
        ("total_tokens", "Total ChatML Tokens (Sys+User+Asst)", "#9333ea"),
    ]
    for ax, (col, title, color) in zip(axes, cols):
        axes_data = df[col]
        ax.hist(axes_data, bins=40, color=color, alpha=0.85, edgecolor="white")
        ax.axvline(axes_data.mean(), color="black", linestyle="--", linewidth=1.2, label=f"Mean: {axes_data.mean():.1f}")
        ax.axvline(axes_data.quantile(0.95), color="#dc2626", linestyle=":", linewidth=1.5, label=f"P95: {axes_data.quantile(0.95):.0f}")
        ax.set_title(title)
        ax.set_xlabel("Tokens")
        ax.set_ylabel("Count")
        ax.legend()
    plt.tight_layout()
    fig.savefig(plots_dir / "token_length_distributions.png", dpi=150)
    plt.close(fig)


def _describe_series(series: pd.Series) -> dict[str, float]:
    """Return standard descriptive statistics including percentiles for a numeric series"""

    return {
        "min": int(series.min()),
        "p50": float(series.median()),
        "mean": round(float(series.mean()), 2),
        "p95": float(series.quantile(0.95)),
        "p99": float(series.quantile(0.99)),
        "max": int(series.max()),
    }

