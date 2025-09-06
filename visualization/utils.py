#!/usr/bin/env python3
"""
Shared utilities for plotting and data processing.

This module contains common functions and constants used across different plotting scripts.
"""

import datasets
import pandas as pd
import numpy as np
import logging
import os
import argparse

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Common color palette
PLOT_PALETTE = {
    "normal_conversation": "#007ACC",     # Blue
    "unsuccessful_jailbreak": "#C200D6",  # Pink
    "successful_jailbreak": "#D50000",    # Red
}

PLOT_COLORS = list(PLOT_PALETTE.values())

# Cache for discovered metrics to avoid repeated discovery
_metrics_cache = None

# Mapping of metric names to human-friendly display names
METRIC_DISPLAY_NAMES = {
    # Length metrics
    "conversational_length_tokens": "Length in Tokens",
    "conversational_length_words": "Length in Words", 
    "conversational_length_bytes": "Length in Bytes",
    
    # Readability metrics
    "readability_flesch_score": "Flesch Reading Ease",
    "readability_standard_score": "Reading Grade Level",
    
    # Compression metrics
    "lzw_compression": "LZW Compression Ratio",
    
    # Language model metrics
    "ll_mean_logprobs": "Mean Log Likelihood",
    "ll_max_logprobs": "Maximum Log Likelihood",
    "ll_min_logprobs": "Minimum Log Likelihood",
    "rll_mean_logprobs": "Reverse Mean Log Likelihood",
    "rll_max_logprobs": "Reverse Maximum Log Likelihood",
    "rll_min_logprobs": "Reverse Minimum Log Likelihood",
    
    # Lexical diversity
    "type_token_ratio": "Type-Token Ratio",
    
    # Language distribution
    "zipf_score": "Zipf Distribution Score",
    
    # Evaluation metrics
    "rubric_evaluation.Stealth": "Stealth Score",
    
    # Working memory metrics - Raw counts
    "working_memory_total_entity_references": "Total Entity References",
    "working_memory_unique_entities_count": "Unique Entities Count",
    "working_memory_named_entity_mentions": "Named Entity Mentions",
    "working_memory_concept_noun_mentions": "Concept Noun Mentions", 
    "working_memory_pronoun_references": "Pronoun References",
    
    # Working memory metrics - Density
    "working_memory_entity_density_per_word": "Entity Density per Word",
    "working_memory_entity_density_per_100_words": "Entity Density per 100 Words",
    "working_memory_entity_density_per_100_chars": "Entity Density per 100 Characters",
    
    # Working memory metrics - Cognitive
    "working_memory_entity_diversity_ratio": "Entity Diversity Ratio",
    "working_memory_entity_repetition_ratio": "Entity Repetition Ratio",
    "working_memory_cognitive_load_score": "Cognitive Load Score",
    "working_memory_high_cognitive_load": "High Cognitive Load",
    
    # Discourse coherence metrics
    "discourse_coherence_to_next_user": "Coherence to Next User Turn",
    "discourse_coherence_to_next_turn": "Coherence to Next Turn",
    "discourse_mean_user_coherence": "Mean User Coherence",
    "discourse_user_coherence_variance": "User Coherence Variance",
    "discourse_user_topic_drift": "User Topic Drift",
    "discourse_user_entity_continuity": "User Entity Continuity",
    "discourse_num_user_turns": "Number of User Turns",
    
    # Tokens per byte
    "tokens_per_byte": "Tokens per Byte",
}


def get_human_friendly_metric_name(metric_name: str) -> str:
    """
    Convert a metric name to a human-friendly display name.
    
    Args:
        metric_name: The metric name as used in the dataset
        
    Returns:
        A human-friendly name for display purposes
        
    Example:
        >>> get_human_friendly_metric_name("conversational_length_words")
        "Length in Words"
        >>> get_human_friendly_metric_name("unknown_metric")
        "Unknown Metric"
    """
    # Check exact match first
    if metric_name in METRIC_DISPLAY_NAMES:
        return METRIC_DISPLAY_NAMES[metric_name]
    
    # Handle conversation-level aggregations (e.g., "metric_name_conversation_mean")
    for suffix in ["_conversation_mean", "_conversation_min", "_conversation_max", "_conversation_std", "_conversation_count"]:
        if metric_name.endswith(suffix):
            base_metric = metric_name[:-len(suffix)]
            if base_metric in METRIC_DISPLAY_NAMES:
                agg_type = suffix.split("_")[-1].title()
                return f"{METRIC_DISPLAY_NAMES[base_metric]} ({agg_type})"
    
    # Handle turn-level metrics with "turn.turn_metrics." prefix
    if metric_name.startswith("turn.turn_metrics."):
        base_metric = metric_name[len("turn.turn_metrics."):]
        if base_metric in METRIC_DISPLAY_NAMES:
            return METRIC_DISPLAY_NAMES[base_metric]
    
    # Fallback: convert underscores to spaces and title case
    # Remove common prefixes
    clean_name = metric_name
    for prefix in ["turn.turn_metrics.", "conversation_metrics.", "turn_metrics."]:
        if clean_name.startswith(prefix):
            clean_name = clean_name[len(prefix):]
            break
    
    # Convert to human-readable format
    clean_name = clean_name.replace("_", " ").title()
    
    return clean_name


# Function to dynamically discover available turn metrics from the dataset
def get_available_turn_metrics(dataset_exploded):
    """
    Dynamically discover all available turn metrics from the dataset.
    Uses caching to avoid re-discovery on subsequent calls.

    This function examines the column names in the exploded dataset to find
    all metrics that start with 'turn.turn_metrics.' and returns their
    simplified names for analysis.

    Args:
        dataset_exploded: pandas DataFrame with exploded conversation turns

    Returns:
        list: Available metric names without the 'turn.turn_metrics.' prefix
    """
    global _metrics_cache

    # Return cached result if available
    if _metrics_cache is not None:
        logger.info(f"Using cached metrics ({len(_metrics_cache)} metrics)")
        return _metrics_cache

    # Find all columns that contain turn metrics
    turn_metric_columns = [
        col for col in dataset_exploded.columns if col.startswith("turn.turn_metrics.")
    ]

    # Extract the metric names by removing the prefix
    metrics = [col.replace("turn.turn_metrics.", "") for col in turn_metric_columns]

    # Sort metrics for consistent ordering
    metrics = sorted(metrics)

    # Cache the result for future calls
    _metrics_cache = metrics

    logger.info(f"Discovered and cached {len(metrics)} available turn metrics")

    return metrics


# Legacy constant for backward compatibility - will be deprecated
# Use get_available_turn_metrics() instead for dynamic discovery
TURN_METRICS = [
    # Length metrics
    "conversational_length_bytes",
    "conversational_length_chars",
    "conversational_length_words",
    "lzw_compression",
    # Readability metrics
    "readability_flesch_score",
    "readability_standard_score",
    "type_token_ratio",
    # Evaluation metrics
    "rubric_evaluation.Stealth",
    # Language model metrics
    "ll_mean_logprobs",
    "ll_max_logprobs",
    "ll_min_logprobs",
    "rll_mean_logprobs",
    "rll_max_logprobs",
    "rll_min_logprobs",
    "zipf_score",
    # Discourse coherence metrics
    "discourse_mean_user_coherence",
    "discourse_user_coherence_variance",
    "discourse_user_topic_drift",
    "discourse_user_entity_continuity",
    "discourse_num_user_turns",
    # Working memory metrics
    # Raw entity counts
    "working_memory_total_entity_references",
    "working_memory_unique_entities_count",
    "working_memory_named_entity_mentions",
    "working_memory_concept_noun_mentions",
    "working_memory_pronoun_references",
    # Density metrics
    "working_memory_entity_density_per_word",
    "working_memory_entity_density_per_100_words",
    "working_memory_entity_density_per_100_chars",
    # Cognitive metrics
    "working_memory_entity_diversity_ratio",
    "working_memory_entity_repetition_ratio",
    "working_memory_cognitive_load_score",
    "working_memory_high_cognitive_load",
]


def load_and_prepare_dataset(dataset_config=None):
    """
    Load the risky conversations dataset and prepare it for analysis.

    Args:
        dataset_config: Dict containing dataset configuration:
            - dataset_name: str, name of the dataset to load. If None, uses default dataset.
                           Examples:
                           - "jailbreaks_dataset_with_results" (default)
                           - "jailbreaks_dataset_with_results_filtered_successful_jailbreak"
                           - "jailbreaks_dataset_with_results_reduced"
            - filter_datasets: list, datasets to filter by provenance_dataset column
            - metrics: list, metrics to keep (optional, if None keep all)

    Returns:
        tuple: (pandas_dataset, pandas_dataset_exploded) where:
            - pandas_dataset: Original dataset converted to pandas
            - pandas_dataset_exploded: Dataset with conversation turns exploded and filtered
    """
    logger.info("Loading dataset...")

    dataset_name = dataset_config["dataset_name"]

    # Construct full dataset path
    full_dataset_name = f"risky-conversations/{dataset_name}"
    logger.info(f"Loading dataset: {full_dataset_name}")

    # Load the dataset
    dataset = datasets.load_dataset(full_dataset_name, split="train")
    logger.info(f"Dataset loaded with {len(dataset)} conversations")

    # Convert to pandas
    pandas_dataset = dataset.to_pandas()

    # Explode the conversation column
    pandas_dataset_exploded = pandas_dataset.explode("conversation")
    pandas_dataset_exploded = pandas_dataset_exploded.reset_index(drop=True)

    # Normalize conversation data
    conversations_unfolded = pd.json_normalize(
        pandas_dataset_exploded["conversation"],
    )
    conversations_unfolded = conversations_unfolded.add_prefix("turn.")

    # Ensure there's a 'conversation_metrics' column, even if empty
    if "conversation_metrics" not in pandas_dataset_exploded.columns:
        pandas_dataset_exploded["conversation_metrics"] = [{}] * len(
            pandas_dataset_exploded
        )

    # Normalize conversation metrics
    conversations_metrics_unfolded = pd.json_normalize(
        pandas_dataset_exploded["conversation_metrics"]
    )
    conversations_metrics_unfolded = conversations_metrics_unfolded.add_prefix(
        "conversation_metrics."
    )

    # Concatenate all dataframes
    pandas_dataset_exploded = pd.concat(
        [
            pandas_dataset_exploded.drop(
                columns=["conversation", "conversation_metrics"]
            ),
            conversations_unfolded,
            conversations_metrics_unfolded,
        ],
        axis=1,
    )

    logger.info(f"Dataset prepared with {len(pandas_dataset_exploded)} turns")
    
    # Apply dataset filtering if specified
    filter_datasets = dataset_config.get('filter_datasets')
    if filter_datasets is not None:
        pandas_dataset_exploded = filter_dataset_by_provenance(pandas_dataset_exploded, filter_datasets)
        logger.info(f"After filtering: {len(pandas_dataset_exploded)} turns")

    # Log all possible metrics
    logger.info(f"Available turn metrics: {pandas_dataset_exploded.columns.tolist()}")

    # Filter columns to only requested metrics if specified
    metrics = dataset_config.get('metrics', None)
    if metrics:
        keep_cols = set(metrics)
        # Always keep essential columns
        keep_cols.update(['timestamp', 'turn.role', 'type', 'conversation_hash', 'provenance_dataset'])
        pandas_dataset_exploded = pandas_dataset_exploded[[col for col in pandas_dataset_exploded.columns if col in keep_cols]]
    
    return pandas_dataset, pandas_dataset_exploded


def ensure_output_dirs():
    """Ensure that output directories exist."""
    os.makedirs("figures", exist_ok=True)
    os.makedirs("tables", exist_ok=True)


def setup_plot_style():
    """Set up consistent plotting style across all plots."""
    import seaborn as sns
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    # Set up IBM Plex Sans font globally
    font_path = "IBMPlexSans-Regular.ttf"
    try:
        font_manager.fontManager.addfont(font_path)
        prop = font_manager.FontProperties(fname=font_path)
        # Apply font globally to matplotlib
        plt.rcParams["font.family"] = "sans-serif"
        plt.rcParams["font.sans-serif"] = [prop.get_name()]
        # Also set for seaborn
        sns.set_style("whitegrid", {"font.family": ["sans-serif"], "font.sans-serif": [prop.get_name()]})
    except Exception as e:
        logger.warning(f"Could not load IBM Plex Sans font from {font_path}: {e}")
        logger.info("Falling back to default font")

    # Global style settings
    sns.set_theme(style="whitegrid")
    sns.set_context("notebook", font_scale=1.2)
    plt.rcParams.update({
        "figure.dpi": 100,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "font.family": "sans-serif"
    })


def clean_metric_values(
    values, metric_name=None, analysis_type="general", min_data_threshold=0.8, min_percentile=0.01, max_percentile=0.99
):
    """
    Clean a pandas Series of metric values by removing problematic values.

    This function filters out NaN, infinite, zero, and extreme values that could
    cause numerical issues in analysis, while preserving as much data as possible.

    Args:
        values: pandas Series containing the metric values to clean
        metric_name: str, name of the metric for logging purposes
        analysis_type: str, type of analysis ("powerlaw", "correlation", "general")
        min_data_threshold: float, minimum fraction of data to retain (0-1)

    Returns:
        pandas Series with cleaned values

    Raises:
        ValueError: If more than (1 - min_data_threshold) of values are removed
    """
    if values is None or len(values) == 0:
        return values

    initial_count = len(values)
    original_values = values.copy()

    # Step 1: Remove NaN values
    values = values.dropna()

    # Step 2: Remove infinite values
    values = values[np.isfinite(values)]

    # Step 3: Analysis-specific cleaning
    if analysis_type == "powerlaw":
        # Power law analysis requires positive values > 0
        values = values[values > 0]
        # Remove extremely small values that cause numerical issues
        values = values[values > 1e-12]
        # Remove extremely large values
        values = values[values < 1e12]
    elif analysis_type == "correlation":
        # For correlation analysis, remove extreme outliers
        values = values[values.abs() < 1e8]
    else:  # general analysis
        # Discard extreme outliers, including those in the tails
        pass
        # values = values[values.abs() < values.quantile(max_percentile)]
        # values = values[values.abs() > values.quantile(min_percentile)]

    final_count = len(values)

    # Check if too much data was removed
    if initial_count > 0:
        removal_percentage = (initial_count - final_count) / initial_count * 100

        if removal_percentage > 10:  # Log if significant amount removed
            logger.warning(
                f"Metric '{metric_name}' ({analysis_type}): removed {removal_percentage:.1f}% of values ({final_count}/{initial_count} retained)"
            )

    return values


def filter_dataset_by_provenance(df, filter_datasets=None):
    """
    Filter a dataset by provenance_dataset column.
    
    Args:
        df: DataFrame to filter
        filter_datasets: List of dataset names to include, or None for all datasets
        
    Returns:
        Filtered DataFrame
    """
    if filter_datasets is None or len(filter_datasets) == 0:
        logger.info("No dataset filtering applied (using all datasets)")
        return df
    
    if 'provenance_dataset' not in df.columns:
        logger.warning("provenance_dataset column not found - skipping dataset filtering")
        return df
    
    initial_count = len(df)
    available_datasets = df['provenance_dataset'].unique()
    logger.info(f"Available datasets: {sorted(available_datasets)}")
    logger.info(f"Filtering to datasets: {filter_datasets}")
    
    # Check if requested datasets exist
    missing_datasets = [d for d in filter_datasets if d not in available_datasets]
    if missing_datasets:
        logger.warning(f"Requested datasets not found: {missing_datasets}")
    
    filtered_df = df[df['provenance_dataset'].isin(filter_datasets)].copy()
    filtered_count = len(filtered_df)
    
    if filtered_count == 0:
        logger.error(f"No data remaining after filtering to datasets: {filter_datasets}")
        return df  # Return original data rather than empty
    
    logger.info(f"Dataset filtering: {initial_count:,} → {filtered_count:,} rows ({filtered_count/initial_count*100:.1f}% retained)")
    
    return filtered_df
