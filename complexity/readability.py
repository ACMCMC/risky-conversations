import logging
import random
from pathlib import Path
from typing import Any, List, Mapping, Tuple

import datasets
from complexity import experiment_utils
import numpy as np
import textstat
import torch

from complexity import dataset_utils
from complexity.utils import try_except_decorator, num_proc_to_use

logger = logging.getLogger(__name__)


def get_flesch_score(content: str):
    flesch_score = textstat.flesch_reading_ease(content)
    # Assert that the Flesch score is a float and not a nan
    assert isinstance(flesch_score, float)
    return flesch_score


def get_readability_standard_score(content: str):
    readability_standard_score = textstat.text_standard(content, float_output=True)
    # Assert that the score is a float and not a nan
    assert isinstance(readability_standard_score, float)
    return readability_standard_score


def process_dataset_flesch(ds: datasets.Dataset):
    """
    Adds Flesch score to each utterance
    """

    def add_turn_metrics(example):
        for turn in example["conversation"]:
            turn.setdefault("turn_metrics", {})["readability_flesch_score"] = (
                get_flesch_score(turn["content"])
            )
        return example

    ds_with_flesch = ds.map(
        add_turn_metrics,
        num_proc=num_proc_to_use,
        batched=False,
    )

    return ds_with_flesch


def process_dataset_readability_standard_score(ds: datasets.Dataset):
    """
    Adds readability standard score to each utterance (https://github.com/textstat/textstat?tab=readme-ov-file#readability-consensus-based-upon-all-the-above-tests)
    """

    def add_turn_metrics(example):
        for turn in example["conversation"]:
            turn.setdefault("turn_metrics", {})["readability_standard_score"] = (
                get_readability_standard_score(turn["content"])
            )
        return example

    ds_with_readability_standard_score = ds.map(
        add_turn_metrics,
        num_proc=num_proc_to_use,
        batched=False,
    )

    return ds_with_readability_standard_score


@try_except_decorator
def run_analysis(
    dataset: datasets.Dataset,
    random_seed: int = 42,
    **kwargs,
):
    # Run turn-level analysis
    # Disabled Flesch score calculation - keeping code for future use
    # processed_ds, _ = experiment_utils.run_analysis_mean_std(
    #     dataset=dataset,
    #     name_of_metric="readability_flesch_score",
    #     process_dataset_fn=process_dataset_flesch,
    #     random_seed=random_seed,
    # )
    processed_ds, _ = experiment_utils.run_analysis_mean_std(
        dataset=dataset,  # Use original dataset since Flesch is disabled
        name_of_metric="readability_standard_score",
        process_dataset_fn=process_dataset_readability_standard_score,
        random_seed=random_seed,
    )

    # Add conversation-level aggregations
    metric_names = ["readability_standard_score"]  # Only standard score now
    processed_ds = experiment_utils.add_conversation_level_aggregations(
        processed_ds, metric_names
    )

    # Run conversation-level analysis
    _, conversation_metrics = experiment_utils.run_conversation_level_analysis(
        processed_ds, metric_names, "readability"
    )

    return processed_ds, conversation_metrics
