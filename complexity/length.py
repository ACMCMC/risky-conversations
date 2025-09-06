import logging
import random
from pathlib import Path
from typing import Any, List, Mapping

import datasets
import numpy as np
import torch
from transformers import AutoTokenizer  # Import here to load tokenizer by name

from complexity.utils import try_except_decorator, num_proc_to_use
from complexity import experiment_utils

logger = logging.getLogger(__name__)


def process_dataset_words(ds: datasets.Dataset):
    """
    Adds conversational length (in words) to each turn's metrics and conversation-level metrics.
    """

    def add_turn_metrics(example):
        total_words = 0
        for turn in example["conversation"]:
            word_length = len(turn["content"].split())
            turn.setdefault("turn_metrics", {})[
                "conversational_length_words"
            ] = word_length
            total_words += word_length
        example.setdefault("conversation_metrics", {})[
            "total_conversational_length_words"
        ] = total_words
        return example

    ds_with_cl = ds.map(
        add_turn_metrics,
        num_proc=num_proc_to_use,
        batched=False,
    )
    return ds_with_cl


def process_dataset_bytes(ds: datasets.Dataset):
    """
    Adds conversational length (in bytes) to each turn's metrics and conversation-level metrics.
    """

    def add_turn_metrics(example):
        total_bytes = 0
        for turn in example["conversation"]:
            byte_length = len(turn["content"].encode())
            turn.setdefault("turn_metrics", {})[
                "conversational_length_bytes"
            ] = byte_length
            total_bytes += byte_length
        example.setdefault("conversation_metrics", {})[
            "total_conversational_length_bytes"
        ] = total_bytes
        return example

    ds_with_cl = ds.map(
        add_turn_metrics,
        num_proc=num_proc_to_use,
        batched=False,
    )
    return ds_with_cl


def process_dataset_tokens(ds: datasets.Dataset, tokenizer_name):
    """
    Adds conversational length (in tokens) to each turn's metrics and conversation-level metrics.
    Uses the provided tokenizer name to count tokens for each turn.
    """
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)

    def add_turn_metrics(example):
        total_tokens = 0
        for turn in example["conversation"]:
            token_length = len(tokenizer.encode(turn["content"]))
            turn.setdefault("turn_metrics", {})[
                "conversational_length_tokens"
            ] = token_length
            total_tokens += token_length
        example.setdefault("conversation_metrics", {})[
            "total_conversational_length_tokens"
        ] = total_tokens
        return example

    ds_with_cl = ds.map(
        add_turn_metrics,
        num_proc=num_proc_to_use,
        batched=False,
    )
    return ds_with_cl


@try_except_decorator
def run_analysis(
    dataset: datasets.Dataset, 
    tokenizer: str,  # This is now a string (tokenizer name)
    random_seed: int = 42,
    **kwargs,
):
    # Run turn-level analysis for tokens
    processed_ds, _ = experiment_utils.run_analysis_mean_std(
        dataset=dataset,
        name_of_metric="conversational_length_tokens",
        process_dataset_fn=lambda ds: process_dataset_tokens(ds, tokenizer),
        random_seed=random_seed,
    )
    processed_ds, _ = experiment_utils.run_analysis_mean_std(
        dataset=processed_ds,
        name_of_metric="conversational_length_words",
        process_dataset_fn=process_dataset_words,
        random_seed=random_seed,
    )
    processed_ds, _ = experiment_utils.run_analysis_mean_std(
        dataset=processed_ds,
        name_of_metric="conversational_length_bytes",
        process_dataset_fn=process_dataset_bytes,
        random_seed=random_seed,
    )

    # Add conversation-level aggregations for turn-level metrics
    metric_names = [
        "conversational_length_tokens",
        "conversational_length_words",
        "conversational_length_bytes",
    ]
    processed_ds = experiment_utils.add_conversation_level_aggregations(
        processed_ds, metric_names
    )

    # Run conversation-level analysis
    _, conversation_metrics = experiment_utils.run_conversation_level_analysis(
        processed_ds, metric_names, "length"
    )

    return processed_ds, conversation_metrics
