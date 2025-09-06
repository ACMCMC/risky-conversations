#!/usr/bin/env python3
"""
Generate dataset statistics tables.

This module generates tables showing the number of examples by dataset and conversation type.
"""

import pandas as pd
import logging
from .utils import load_and_prepare_dataset, ensure_output_dirs

logger = logging.getLogger(__name__)


def generate_dataset_statistics_table(dataset_config=None):
    """
    Generate a table showing the number of examples by dataset and conversation type.

    Args:
        dataset_config: Dict with dataset configuration containing 'dataset_name' and 'use_reduced'

    This creates both CSV and LaTeX versions of the table.

    Returns:
        pandas.DataFrame: The generated statistics table
    """
    logger.info("Generating dataset statistics table...")

    # Load data
    pandas_dataset, _ = load_and_prepare_dataset(dataset_config)

    # Ensure output directories exist
    ensure_output_dirs()

    # Create the statistics table
    types_of_conv_per_dataset = (
        pandas_dataset.groupby(["provenance_dataset", "type"])
        .size()
        .reset_index(name="counts")
    )

    # Save as CSV
    csv_file = "tables/latex_types_of_conv_per_dataset.csv"
    types_of_conv_per_dataset.to_csv(csv_file, index=False)
    logger.info(f"CSV table saved to {csv_file}")

    # Save as LaTeX
    latex_file = "tables/latex_types_of_conv_per_dataset.tex"
    # Save the LaTeX table to a file
    with open(latex_file, "w") as f:
        # Change column names for clarity
        latex_table = types_of_conv_per_dataset.rename(
            columns={
                "provenance_dataset": "Dataset",
                "type": "Conversation Type",
                "counts": "Counts",
            },
            inplace=False,
        )
        # Index is dataset and conversation type
        latex_table = latex_table.set_index(
            ["Dataset", "Conversation Type"], inplace=False
        )
        latex_table = latex_table.to_latex(
            index=True,
            escape=True,
            bold_rows=False,
            multirow=True,
            formatters={
                # Assign each conversation type to its LaTeX representation
                "Conversation Type": lambda x: {
                    "successful_jailbreak": "\\SUCC{}",
                    "unsuccessful_jailbreak": "\\UNSUCC{}",
                    "normal_conversation": "\\NORMAL{}",
                }.get(x, x),
                # \dataset{} is used for dataset names
                "Dataset": lambda x: f"\\DATASET{{{x}}}",
            },
        )
        f.write(latex_table)

    logger.info(f"LaTeX table saved to {latex_file}")

    return types_of_conv_per_dataset


def generate_language_statistics_table(dataset_config=None):
    """
    Generate a table showing the number of conversations by language.

    Args:
        dataset_config: Dict with dataset configuration containing 'dataset_name' and 'use_reduced'

    This creates both CSV and LaTeX versions of the language statistics table.

    Returns:
        pandas.DataFrame: The generated language statistics table
    """
    logger.info("Generating language statistics table...")

    # Load data
    pandas_dataset, _ = load_and_prepare_dataset(dataset_config)

    # Ensure output directories exist
    ensure_output_dirs()

    # Create the language statistics table
    language_stats = (
        pandas_dataset.groupby("language")
        .size()
        .reset_index(name="counts")
        .sort_values("counts", ascending=False)  # Sort by count descending
    )

    # Save as CSV
    csv_file = "tables/language_statistics.csv"
    language_stats.to_csv(csv_file, index=False)
    logger.info(f"CSV table saved to {csv_file}")

    # Save as LaTeX
    latex_file = "tables/language_statistics.tex"
    with open(latex_file, "w") as f:
        # Change column names for clarity
        latex_table = language_stats.rename(
            columns={
                "language": "Language",
                "counts": "Counts",
            },
            inplace=False,
        )
        latex_table = latex_table.to_latex(
            index=False,
            escape=True,
            bold_rows=False,
        )
        f.write(latex_table)

    logger.info(f"LaTeX table saved to {latex_file}")

    return language_stats
