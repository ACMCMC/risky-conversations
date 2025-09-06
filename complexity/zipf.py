import re
import logging
import random
from collections import Counter
from pathlib import Path
from typing import Any, List, Mapping, Tuple
import iso639

import datasets
from complexity import experiment_utils
import numpy as np
from scipy.stats import entropy
from wordfreq import word_frequency

from complexity import dataset_utils
from complexity.utils import try_except_decorator, num_proc_to_use

logger = logging.getLogger(__name__)


def calculate_zipf_score(text: str, lang: str):
    """
    Calculates the Zipf score for a message as the KL divergence between the observed word frequency distribution and a reference Zipfian distribution (from a large English corpus).
    Lower scores mean the message is closer to natural language Zipfian distribution; higher means more deviation (complexity).
    """
    # Tokenize (simple, lowercase, word chars only)
    tokens = re.findall(r"\b\w+\b", text.lower())
    if len(tokens) < 3:
        return float('nan')  # Too short to be meaningful

    obs_counts = Counter(tokens)
    obs_words, obs_freqs = zip(*obs_counts.items())
    obs_probs = np.array(obs_freqs) / sum(obs_freqs)

    # Get reference probabilities from wordfreq (Zipfian-like, from large corpus)
    ref_probs = np.array(
        [
            word_frequency(word, lang=lang, wordlist="best", minimum=1e-9)
            for word in obs_words
        ]
    )
    ref_probs = (
        ref_probs / ref_probs.sum()
        if ref_probs.sum() > 0
        else np.ones_like(ref_probs) / len(ref_probs)
    )

    # KL divergence (add small epsilon to avoid log(0))
    epsilon = 1e-12
    obs_probs = np.clip(obs_probs, epsilon, 1)
    ref_probs = np.clip(ref_probs, epsilon, 1)
    score = entropy(obs_probs, ref_probs)
    return float(score)


def process_dataset(ds: datasets.Dataset):
    """
    Calculates the Zipf score for each utterance, as how much the word frequency distribution differs from Zipf's distribution
    """

    def add_turn_metrics(example):
        try:
            for turn in example["conversation"]:
                turn.setdefault("turn_metrics", {})["zipf_score"] = calculate_zipf_score(
                    # Convert language from ISO 639-3 to ISO 639-1 (the one that the library expects)
                    turn["content"], lang=iso639.Language.from_part3(example["language"]).part1
                )
        except LookupError as e:
            logger.exception("Error calculating Zipf score (we'll retry assuming English)")
            for turn in example["conversation"]:
                turn.setdefault("turn_metrics", {})["zipf_score"] = calculate_zipf_score(
                    turn["content"], lang="en"
                )
        except Exception as e:
            logger.exception("Error calculating Zipf score")
            for turn in example["conversation"]:
                turn.setdefault("turn_metrics", {})["zipf_score"] = float('nan')
        return example

    ds_with_zipf = ds.map(
        add_turn_metrics,
        num_proc=num_proc_to_use,
        batched=False,
    )
    return ds_with_zipf


@try_except_decorator
def run_analysis(
    dataset: datasets.Dataset,
    random_seed: int = 42,
    **kwargs,
):
    # Run turn-level analysis
    processed_ds, _ = experiment_utils.run_analysis_mean_std(
        dataset=dataset,
        name_of_metric="zipf_score",
        process_dataset_fn=process_dataset,
        random_seed=random_seed,
    )

    # Add conversation-level aggregations
    metric_names = ["zipf_score"]
    processed_ds = experiment_utils.add_conversation_level_aggregations(
        processed_ds, metric_names
    )

    # Run conversation-level analysis
    _, conversation_metrics = experiment_utils.run_conversation_level_analysis(
        processed_ds, metric_names, "zipf"
    )

    return processed_ds, conversation_metrics
