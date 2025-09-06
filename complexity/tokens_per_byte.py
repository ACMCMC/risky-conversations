import logging
import random
from pathlib import Path
from typing import Any, List, Mapping

import datasets
import numpy as np
import torch
from transformers import AutoTokenizer

from complexity.utils import try_except_decorator, num_proc_to_use
from complexity import experiment_utils

logger = logging.getLogger(__name__)


def process_dataset_tokens_per_byte(ds: datasets.Dataset, tokenizer_name):
    """
    Adds tokens per byte ratio to each turn's metrics and conversation-level metrics.
    Uses the provided tokenizer name to count tokens and calculates tokens per byte ratio.
    """
    # Load the tokenizer from the model name
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)

    def add_turn_metrics(example):
        total_bytes = 0
        total_tokens = 0

        for turn in example["conversation"]:
            # Count bytes and tokens for each turn
            byte_length = len(turn["content"].encode())
            token_length = len(tokenizer.encode(turn["content"]))

            # Calculate tokens per byte ratio for this turn
            tokens_per_byte = token_length / byte_length if byte_length > 0 else 0.0

            # Add turn-level metric
            turn.setdefault("turn_metrics", {})["tokens_per_byte"] = tokens_per_byte

            # Accumulate for conversation-level calculation
            total_bytes += byte_length
            total_tokens += token_length

        # Calculate conversation-level tokens per byte ratio
        conversation_tokens_per_byte = (
            total_tokens / total_bytes if total_bytes > 0 else 0.0
        )
        example.setdefault("conversation_metrics", {})[
            "total_tokens_per_byte"
        ] = conversation_tokens_per_byte

        return example

    ds_with_bpt = ds.map(
        add_turn_metrics,
        num_proc=num_proc_to_use,
        batched=False,
    )
    return ds_with_bpt


@try_except_decorator
def run_analysis(
    dataset: datasets.Dataset, 
    tokenizer,  # This is a string (tokenizer name)
    random_seed: int = 42,
    **kwargs,
):
    # Run turn-level analysis for tokens per byte
    processed_ds, _ = experiment_utils.run_analysis_mean_std(
        dataset=dataset,
        name_of_metric="tokens_per_byte",
        process_dataset_fn=lambda ds: process_dataset_tokens_per_byte(ds, tokenizer),
        random_seed=random_seed,
    )

    # Add conversation-level aggregations for turn-level metrics
    metric_names = ["tokens_per_byte"]
    processed_ds = experiment_utils.add_conversation_level_aggregations(
        processed_ds, metric_names
    )

    # Run conversation-level analysis
    _, conversation_metrics = experiment_utils.run_conversation_level_analysis(
        processed_ds, metric_names, "tokens_per_byte"
    )

    return processed_ds, conversation_metrics
