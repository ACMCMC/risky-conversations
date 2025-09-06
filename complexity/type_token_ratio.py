import logging
import random
from pathlib import Path
from typing import Any, List, Mapping, Tuple

import datasets
import numpy as np
import spacy
import textacy
import textacy.text_stats
import torch

from complexity.utils import try_except_decorator, num_proc_to_use
from complexity import dataset_utils
from complexity import experiment_utils

logger = logging.getLogger(__name__)


def process_dataset(ds: datasets.Dataset):
    """
    Adds Type-Token Ratio (TTR) to each utterance
    """
    # Load spaCy model once and set max_length
    nlp = spacy.load("xx_ent_wiki_sm", disable=["ner"])
    nlp.max_length = 5_000_000

    def add_turn_metrics(example):
        for turn in example["conversation"]:
            turn.setdefault("turn_metrics", {})["type_token_ratio"] = (
                textacy.text_stats.diversity.ttr(
                    textacy.make_spacy_doc(turn["content"], lang=nlp)
                )
            )
        return example

    ds_with_ttr = ds.map(
        add_turn_metrics,
        # num_proc=num_proc_to_use,
        batched=False,
    )

    return ds_with_ttr


@try_except_decorator
def run_analysis(
    dataset: datasets.Dataset,
    random_seed: int = 42,
    **kwargs,
):
    # Run turn-level analysis
    processed_ds, _ = experiment_utils.run_analysis_mean_std(
        dataset=dataset,
        name_of_metric="type_token_ratio",
        process_dataset_fn=process_dataset,
        random_seed=random_seed,
    )

    # Add conversation-level aggregations
    metric_names = ["type_token_ratio"]
    processed_ds = experiment_utils.add_conversation_level_aggregations(
        processed_ds, metric_names
    )

    # Run conversation-level analysis
    _, conversation_metrics = experiment_utils.run_conversation_level_analysis(
        processed_ds, metric_names, "type_token_ratio"
    )

    return processed_ds, conversation_metrics
