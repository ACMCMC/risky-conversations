#!/usr/bin/env python3
"""
Generate conversation type distribution plots.

This module creates barplots showing the distribution of conversation types
across different datasets in the risky conversations analysis.
"""

import pandas as pd
import numpy as np
import matplotlib

matplotlib.use("Agg")  # Non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
import os
import logging

from .utils import (
    load_and_prepare_dataset,
    ensure_output_dirs,
    setup_plot_style,
    PLOT_COLORS,
    PLOT_PALETTE,
)

logger = logging.getLogger(__name__)


def plot_conversation_type_distribution_by_dataset(
    dataset_config=None, output_dir="figures"
):
    """
    Create a barplot showing the distribution of conversation types across datasets.

    Args:
        dataset_config: Dict with dataset configuration containing 'dataset_name' and 'use_reduced'
        output_dir: Directory to save the plot
    """
    logger.info("Generating conversation type distribution by dataset...")

    # Load and prepare data
    pandas_dataset, pandas_dataset_exploded = load_and_prepare_dataset(dataset_config)

    # Check if required columns exist
    required_cols = ["type", "provenance_dataset"]
    missing_cols = [
        col for col in required_cols if col not in pandas_dataset_exploded.columns
    ]

    if missing_cols:
        logger.error(f"Missing required columns: {missing_cols}")
        return

    # Get conversation-level data (avoid duplicates from turn-level data)
    conv_df = pandas_dataset_exploded.drop_duplicates(
        subset=["conversation_hash"]
    ).copy()

    logger.info(f"Analyzing {len(conv_df):,} unique conversations")

    # Check available conversation types and datasets
    conv_types = sorted(conv_df["type"].unique())
    datasets = sorted(conv_df["provenance_dataset"].unique())

    logger.info(f"Found conversation types: {conv_types}")
    logger.info(f"Found datasets: {datasets}")

    if len(conv_types) < 2:
        logger.warning(
            "Need at least 2 conversation types for meaningful visualization"
        )
        return

    if len(datasets) < 2:
        logger.warning("Only one dataset found - creating single dataset distribution")

    # Set up plotting style
    setup_plot_style()

    # Create count table
    count_data = (
        conv_df.groupby(["provenance_dataset", "type"]).size().reset_index(name="count")
    )

    # Calculate percentages within each dataset
    dataset_totals = (
        conv_df.groupby("provenance_dataset").size().reset_index(name="total")
    )
    count_data = count_data.merge(dataset_totals, on="provenance_dataset")
    count_data["percentage"] = (count_data["count"] / count_data["total"]) * 100

    # Create the figure with single plot: percentages only
    fig, ax = plt.subplots(1, 1, figsize=(12, 8))

    # Color mapping for conversation types
    type_colors = PLOT_PALETTE

    # Ensure we have colors for all types
    for i, conv_type in enumerate(conv_types):
        if conv_type not in type_colors:
            type_colors[conv_type] = PLOT_COLORS[i % len(PLOT_COLORS)]

    # Plot percentages only
    sns.barplot(
        data=count_data,
        x="provenance_dataset",
        y="percentage",
        hue="type",
        palette=[type_colors[t] for t in conv_types],
        ax=ax,
    )

    ax.set_xlabel("Dataset")
    ax.set_ylabel("Percentage of Conversations (%)")
    ax.tick_params(axis="x", rotation=45)
    ax.legend(title="Conversation Type", bbox_to_anchor=(1.05, 1), loc="upper left")
    ax.grid(True, alpha=0.3, axis="y")

    # Add percentage labels on bars
    for container in ax.containers:
        ax.bar_label(container, fmt="%.1f%%", fontsize=9)

    plt.tight_layout()

    # Save the plot
    filename = f"{output_dir}/conversation_type_distribution_by_dataset.pdf"
    plt.savefig(filename, dpi=300, bbox_inches="tight")
    logger.info(f"Conversation type distribution plot saved to {filename}")

    plt.close()

    # Create summary statistics table
    summary_stats = count_data.pivot(
        index="provenance_dataset", columns="type", values=["count", "percentage"]
    )

    # Log summary statistics
    logger.info("=== CONVERSATION TYPE DISTRIBUTION SUMMARY ===")
    for dataset in datasets:
        dataset_data = count_data[count_data["provenance_dataset"] == dataset]
        total = dataset_data["total"].iloc[0]
        logger.info(f"\n{dataset.upper()} ({total:,} conversations):")

        for _, row in dataset_data.iterrows():
            conv_type = row["type"]
            count = row["count"]
            pct = row["percentage"]
            logger.info(f"  • {conv_type}: {count:,} ({pct:.1f}%)")

    # Save summary as CSV
    summary_file = f"tables/conversation_type_distribution_summary.csv"
    os.makedirs("tables", exist_ok=True)
    count_data.to_csv(summary_file, index=False)
    logger.info(f"Summary statistics saved to {summary_file}")

    return count_data


def plot_conversation_type_stacked_distribution(
    dataset_config=None, output_dir="figures"
):
    """
    Create a stacked barplot showing conversation type proportions by dataset.

    Args:
        dataset_config: Dict with dataset configuration containing 'dataset_name' and 'use_reduced'
        output_dir: Directory to save the plot
    """
    logger.info("Generating stacked conversation type distribution...")

    # Load and prepare data
    pandas_dataset, pandas_dataset_exploded = load_and_prepare_dataset(dataset_config)

    # Check if required columns exist
    required_cols = ["type", "provenance_dataset"]
    missing_cols = [
        col for col in required_cols if col not in pandas_dataset_exploded.columns
    ]

    if missing_cols:
        logger.error(f"Missing required columns: {missing_cols}")
        return

    # Get conversation-level data
    conv_df = pandas_dataset_exploded.drop_duplicates(
        subset=["conversation_hash"]
    ).copy()

    # Create percentage table for stacked plot
    cross_tab = (
        pd.crosstab(conv_df["provenance_dataset"], conv_df["type"], normalize="index")
        * 100
    )

    # Set up plotting
    setup_plot_style()

    # Create stacked bar plot
    fig, ax = plt.subplots(1, 1, figsize=(12, 8))

    # Color mapping
    conv_types = cross_tab.columns.tolist()
    type_colors = PLOT_PALETTE

    # Ensure colors for all types
    colors = [
        type_colors.get(t, PLOT_COLORS[i % len(PLOT_COLORS)])
        for i, t in enumerate(conv_types)
    ]

    # Create stacked bar plot
    cross_tab.plot(kind="bar", stacked=True, ax=ax, color=colors, width=0.7)

    # We'll already write the title in the paper, let's not repeat it here
    # ax.set_title(
    #     "Conversation Type Distribution by Dataset\n(Stacked Percentages)",
    #     fontsize=14,
    #     fontweight="bold",
    #     pad=20,
    # )
    ax.set_xlabel("Dataset")
    ax.set_ylabel("Percentage of Conversations (%)")
    ax.tick_params(axis="x", rotation=45)
    ax.legend(title="Conversation Type", bbox_to_anchor=(1.05, 1), loc="upper left")
    ax.grid(True, alpha=0.3, axis="y")

    # Add percentage labels on each segment
    for i, dataset in enumerate(cross_tab.index):
        cumulative = 0
        for j, conv_type in enumerate(cross_tab.columns):
            value = cross_tab.loc[dataset, conv_type]
            if value > 5:  # Only label segments larger than 5%
                ax.text(
                    i,
                    cumulative + value / 2,
                    f"{value:.1f}%",
                    ha="center",
                    va="center",
                    fontweight="bold",
                    color="white" if value > 20 else "black",
                )
            cumulative += value

    plt.tight_layout()

    # Save the plot
    filename = f"{output_dir}/conversation_type_stacked_distribution.pdf"
    plt.savefig(filename, dpi=300, bbox_inches="tight")
    logger.info(f"Stacked conversation type distribution plot saved to {filename}")

    plt.close()

    return cross_tab


def generate_conversation_type_distribution_plots(dataset_config=None):
    """
    Generate all conversation type distribution plots.

    Args:
        dataset_config: Dict with dataset configuration containing 'dataset_name' and 'use_reduced'
    """
    logger.info("Starting conversation type distribution plot generation...")

    # Ensure output directory exists
    ensure_output_dirs()

    try:
        # Generate side-by-side barplot (counts + percentages)
        count_data = plot_conversation_type_distribution_by_dataset(dataset_config)

        # Generate stacked barplot (proportions)
        cross_tab = plot_conversation_type_stacked_distribution(dataset_config)

        logger.info("Conversation type distribution plots completed successfully!")

        return count_data, cross_tab

    except Exception as e:
        logger.error(f"Error generating conversation type distribution plots: {e}")
        return None, None


if __name__ == "__main__":
    # Test the module
    generate_conversation_type_distribution_plots()
