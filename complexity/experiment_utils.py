import random
import numpy as np
import torch
from pathlib import Path
from typing import List, Any, Tuple, Mapping
import datasets
from complexity import dataset_utils
from complexity.utils import set_random_seeds
import logging

logger = logging.getLogger(__name__)


def add_conversation_level_aggregations(
    dataset: datasets.Dataset, metric_names: List[str]
):
    """
    Add conversation-level aggregations (mean, min, max) for specified turn-level metrics.

    Args:
        dataset: Dataset with turn-level metrics in turn_metrics
        metric_names: List of metric names to aggregate at conversation level

    Returns:
        Dataset with conversation-level aggregations added to conversation_metrics
    """

    def aggregate_conversation_metrics(example):
        conversation_metrics = example.get("conversation_metrics", {})

        for metric_name in metric_names:
            # Collect all turn-level metric values for this conversation
            metric_values = []
            for turn in example["conversation"]:
                turn_metrics = turn.get("turn_metrics", {})
                if (
                    metric_name in turn_metrics
                    and turn_metrics[metric_name] is not None
                ):
                    metric_values.append(turn_metrics[metric_name])

            if metric_values:  # Only compute if we have values
                # Handle dict values (e.g., rubric scores with multiple criteria)
                if isinstance(metric_values[0], dict):
                    # Aggregate each key in the dict separately
                    all_keys = set()
                    for mv in metric_values:
                        all_keys.update(mv.keys())
                    
                    for key in all_keys:
                        key_values = [mv.get(key, 0) for mv in metric_values if key in mv]
                        if key_values:
                            conversation_metrics[f"{metric_name}_{key}_conversation_mean"] = float(np.mean(key_values))
                            conversation_metrics[f"{metric_name}_{key}_conversation_min"] = float(np.min(key_values))
                            conversation_metrics[f"{metric_name}_{key}_conversation_max"] = float(np.max(key_values))
                            conversation_metrics[f"{metric_name}_{key}_conversation_std"] = float(np.std(key_values))
                            conversation_metrics[f"{metric_name}_{key}_conversation_count"] = len(key_values)
                else:
                    # Handle scalar values
                    conversation_metrics[f"{metric_name}_conversation_mean"] = float(
                        np.mean(metric_values)
                    )
                    conversation_metrics[f"{metric_name}_conversation_min"] = float(
                        np.min(metric_values)
                    )
                    conversation_metrics[f"{metric_name}_conversation_max"] = float(
                        np.max(metric_values)
                    )
                    conversation_metrics[f"{metric_name}_conversation_std"] = float(
                        np.std(metric_values)
                    )
                    conversation_metrics[f"{metric_name}_conversation_count"] = len(
                        metric_values
                    )

        example["conversation_metrics"] = conversation_metrics
        return example

    return dataset.map(
        aggregate_conversation_metrics, num_proc=dataset_utils.num_proc_to_use
    )


def run_conversation_level_analysis(
    dataset: datasets.Dataset, metric_names: List[str], experiment_name: str = None
):
    """
    Run analysis on conversation-level aggregated metrics.

    Args:
        dataset: Dataset with conversation-level metrics in conversation_metrics
        metric_names: List of metric names to analyze (will look for _conversation_mean, _min, _max variants)
        experiment_name: Name for the experiment (optional)

    Returns:
        Tuple of (processed_dataset, conversation_level_metrics)
    """
    logger.info(f"Starting conversation-level analysis for metrics: {metric_names}")

    try:
        # Extract conversation-level metrics
        conversation_data = []
        for example in dataset:
            conversation_metrics = example.get("conversation_metrics", {})
            conversation_hash = example.get("conversation_hash")

            row = {"conversation_hash": conversation_hash}
            for metric_name in metric_names:
                for agg_type in ["mean", "min", "max", "std", "count"]:
                    key = f"{metric_name}_conversation_{agg_type}"
                    if key in conversation_metrics:
                        row[key] = conversation_metrics[key]

            if len(row) > 1:  # More than just conversation_hash
                conversation_data.append(row)

        if conversation_data:
            import pandas as pd

            conversation_df = pd.DataFrame(conversation_data)

            # Export to CSV
            export_name = (
                experiment_name or "_".join(metric_names) + "_conversation_level"
            )
            export_path = Path(__file__).parent / "results" / export_name
            export_path.mkdir(parents=True, exist_ok=True)
            conversation_df.to_csv(export_path / f"{export_name}.csv", index=False)

            # Compute overall statistics
            overall_metrics = {}
            for metric_name in metric_names:
                for agg_type in ["mean", "min", "max", "std"]:
                    column = f"{metric_name}_conversation_{agg_type}"
                    if column in conversation_df.columns:
                        values = conversation_df[column].dropna()
                        if len(values) > 0:
                            overall_metrics[f"{column}_dataset_mean"] = float(
                                values.mean()
                            )
                            overall_metrics[f"{column}_dataset_std"] = float(
                                values.std()
                            )
                            overall_metrics[f"{column}_dataset_min"] = float(
                                values.min()
                            )
                            overall_metrics[f"{column}_dataset_max"] = float(
                                values.max()
                            )

            if experiment_name:
                dataset_utils.log_metrics(
                    dataset=dataset,
                    experiment_name=f"{experiment_name}_conversation_level",
                    experiment_metrics=overall_metrics,
                )

            logger.info(
                f"Finished conversation-level analysis. Metrics: {overall_metrics}"
            )
            return dataset, overall_metrics
        else:
            logger.warning("No conversation-level metrics found")
            return dataset, {}

    except Exception as e:
        logging.exception("Error in conversation-level analysis")
        return dataset, {}


def run_analysis_mean_std(
    dataset: datasets.Dataset,
    name_of_metric: str,
    process_dataset_fn: callable,
    random_seed: int = 42,
):
    # Set random seeds for reproducibility - includes torch for model operations
    set_random_seeds(random_seed)
    torch.manual_seed(random_seed)  # Additional torch seed for model operations

    logger.info(f"Starting analysis of {name_of_metric}")

    processed_dataset = process_dataset_fn(dataset)
    try:
        metric_scores = (
            dataset_utils.flatten_conversation(processed_dataset)
            .select_columns(["conversation_hash", "turn_metrics"])
            .to_pandas()
            # Select the metric of interest only
            .assign(
                **{
                    name_of_metric: lambda x: x["turn_metrics"].apply(
                        lambda y: y.get(name_of_metric, None)
                    )
                }
            )
            .drop(columns=["turn_metrics"])
            .dropna(subset=[name_of_metric])
        )
        # Export to CSV
        export_path = Path(__file__).parent / "results" / name_of_metric
        export_path.mkdir(parents=True, exist_ok=True)
        metric_scores.to_csv(export_path / f"{name_of_metric}.csv")
        logging.info(f"Metric scores: {metric_scores}")
        mean = metric_scores[name_of_metric].mean()
        # Run .item() if needed
        if isinstance(mean, torch.Tensor):
            mean = mean.item()
        std = metric_scores[name_of_metric].std()
        if isinstance(std, torch.Tensor):
            std = std.item()
        # Ensure they're floats
        mean = float(mean)
        std = float(std)
        metrics = {"mean": mean, "std": std}
        dataset_utils.log_metrics(
            dataset=processed_dataset,
            experiment_name=name_of_metric,
            experiment_metrics=metrics,
        )
    except Exception as e:
        logging.exception("Couldn't log metrics due to an error")
        metrics = {"mean": None, "std": None}
    logger.info(f"Finished analysis of {name_of_metric}. Metrics: {metrics}")
    return processed_dataset, metrics
