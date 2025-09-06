#!/usr/bin/env python3
"""
Generate scale-free (power law) analysis plots.

This module analyzes if complexity scores follow scale-free (power-law) distributions
by fitting power law distributions to the right tail and comparing to alternative distributions.
"""

from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
import powerlaw
import warnings
import logging
from .utils import (
    load_and_prepare_dataset,
    ensure_output_dirs,
    setup_plot_style,
    clean_metric_values,
    get_available_turn_metrics,
    PLOT_PALETTE,
)

logger = logging.getLogger(__name__)

# Suppress powerlaw fitting warnings for cleaner output
warnings.filterwarnings("ignore", category=RuntimeWarning)


def plot_scale_free_analysis(
    dataframe, metrics, output_file, filter_role=None, min_data_points=100
):
    """
    Analyze if the complexity scores follow a scale-free (power-law) distribution.

    This function fits power-law distributions to the right tail of complexity score
    distributions and compares them to alternative distributions (exponential, lognormal).

    Parameters:
    - dataframe: pd.DataFrame, the dataset containing the metrics.
    - metrics: list of str, the list of metric column names to plot.
    - output_file: str, the file path to save the resulting plot.
    - filter_role: str, optional role filter ('user' or 'assistant').
    - min_data_points: int, minimum number of data points required for analysis.

    Returns:
    - tuple: (analysis_results dict, results_df DataFrame) - Analysis results and CSV data.
    """
    logger.info(f"Starting scale-free analysis for {len(metrics)} metrics...")

    import os

    # Prepare CSV results collection
    csv_results = []

    # Set up plotting style
    setup_plot_style()

    if filter_role is not None:
        dataframe = dataframe[dataframe["turn.role"] == filter_role]
        logger.info(f"Filtered to {filter_role} turns: {len(dataframe)} turns")

    # Calculate grid dimensions
    ncols = 3
    nrows = int(np.ceil(len(metrics) / ncols))
    fig, axs = plt.subplots(nrows, ncols, figsize=(24, 6 * nrows))

    # Ensure axs is always 2D for consistent indexing
    if nrows == 1:
        axs = axs.reshape(1, -1)
    if ncols == 1:
        axs = axs.reshape(-1, 1)

    # Store results for summary
    analysis_results = {}
    successful_analyses = 0

    for i, metric in enumerate(metrics):
        try:
            row, col = i // ncols, i % ncols
            ax = axs[row, col]

            dataset_metric_name = f"turn.turn_metrics.{metric}"

            # Skip if metric doesn't exist
            if dataset_metric_name not in dataframe.columns:
                ax.text(
                    0.5,
                    0.5,
                    f"Metric {metric}\nnot found",
                    ha="center",
                    va="center",
                    transform=ax.transAxes,
                )
                ax.set_title(f"{metric} - No Data")
                logger.warning(f"Metric {metric} not found in dataset")
                continue

            metric_results = {}
            plot_count = 0

            # Analyze each conversation type separately
            for conv_type in sorted(dataframe["type"].unique()):
                if pd.isna(conv_type):
                    continue

                type_data = dataframe[dataframe["type"] == conv_type]
                values = type_data[dataset_metric_name]

                # Clean values using the auxiliary function for powerlaw analysis
                try:
                    values = clean_metric_values(
                        values,
                        metric_name=f"{metric}-{conv_type}",
                        analysis_type="powerlaw",
                        min_data_threshold=0.8,
                    )
                except ValueError as e:
                    logger.warning(f"Skipping {metric} - {conv_type}: {e}")
                    continue

                if len(values) < min_data_points:
                    logger.info(
                        f"Skipping {metric} - {conv_type}: insufficient data after cleaning ({len(values)} points)"
                    )
                    continue

                # Fit power law
                try:
                    logger.info(
                        f"Fitting power law for {metric}-{conv_type} with {len(values)} points..."
                    )
                    fit = powerlaw.Fit(
                        values,
                        discrete=False,
                        verbose=False,
                        estimate_discrete=False,  # Skip discrete estimation for speed
                        xmin=None,  # Let it auto-determine xmin
                        xmax=None,  # No upper bound
                        parameter_range=None,  # Use default parameter range
                        fit_optimizer="Nelder-Mead",  # Use Nelder-Mead optimizer for speed
                    )

                    # Get power law parameters
                    alpha = fit.power_law.alpha
                    xmin = fit.power_law.xmin
                    sigma = fit.power_law.sigma

                    # Compare to alternative distributions
                    comparison_results = {}
                    try:
                        R_exp, p_exp = fit.distribution_compare(
                            "power_law", "exponential"
                        )
                        comparison_results["R_exp"] = R_exp
                        comparison_results["p_exp"] = p_exp
                    except Exception as e:
                        logger.warning(
                            f"Error comparing to exponential for {metric}-{conv_type}: {e}"
                        )
                        comparison_results["R_exp"] = np.nan
                        comparison_results["p_exp"] = np.nan

                    try:
                        R_lognorm, p_lognorm = fit.distribution_compare(
                            "power_law", "lognormal"
                        )
                        comparison_results["R_lognorm"] = R_lognorm
                        comparison_results["p_lognorm"] = p_lognorm
                    except Exception as e:
                        logger.warning(
                            f"Error comparing to lognormal for {metric}-{conv_type}: {e}"
                        )
                        comparison_results["R_lognorm"] = np.nan
                        comparison_results["p_lognorm"] = np.nan

                    # Store results for CSV
                    csv_row = {
                        "metric": metric,
                        "conversation_type": conv_type,
                        "role_filter": filter_role if filter_role else "all",
                        "alpha": alpha,
                        "xmin": xmin,
                        "sigma": sigma,
                        "n_points_total": len(values),
                        "n_points_tail": (
                            len(values[values >= xmin]) if xmin is not None else 0
                        ),
                        "R_vs_exponential": comparison_results.get("R_exp", np.nan),
                        "p_vs_exponential": comparison_results.get("p_exp", np.nan),
                        "R_vs_lognormal": comparison_results.get("R_lognorm", np.nan),
                        "p_vs_lognormal": comparison_results.get("p_lognorm", np.nan),
                        "exponential_preferred": comparison_results.get("R_exp", 0) < 0,
                        "lognormal_preferred": comparison_results.get("R_lognorm", 0)
                        < 0,
                        "powerlaw_plausible": (
                            comparison_results.get("p_exp", 0) > 0.05
                            and comparison_results.get("p_lognorm", 0) > 0.05
                        ),
                    }
                    csv_results.append(csv_row)

                    # Store results for return dict
                    metric_results[conv_type] = {
                        "alpha": alpha,
                        "xmin": xmin,
                        "sigma": sigma,
                        "n_points": len(values),
                        "n_tail": (
                            len(values[values >= xmin]) if xmin is not None else 0
                        ),
                        **comparison_results,
                    }

                    # Plot the data and fit
                    color = PLOT_PALETTE.get(conv_type, "#666666")

                    # Plot empirical data (CCDF - Complementary Cumulative Distribution Function)
                    values_sorted = np.sort(values)
                    y_ccdf = 1 - np.arange(1, len(values_sorted) + 1) / len(
                        values_sorted
                    )
                    ax.loglog(
                        values_sorted,
                        y_ccdf,
                        "o",
                        color=color,
                        alpha=0.6,
                        markersize=3,
                        label=f"{conv_type} (n={len(values)})",
                    )

                    # Plot power law fit
                    if xmin is not None and alpha is not None and not np.isnan(alpha):
                        x_fit = np.logspace(
                            np.log10(xmin), np.log10(values_sorted[-1]), 100
                        )
                        y_fit = (x_fit / xmin) ** (-alpha + 1)
                        ax.loglog(
                            x_fit,
                            y_fit,
                            "-",
                            color=color,
                            linewidth=2,
                            alpha=0.8,
                            label=f"{conv_type} fit (α={alpha:.2f})",
                        )

                    plot_count += 1

                except Exception as e:
                    logger.warning(f"Error fitting {metric} - {conv_type}: {e}")
                    continue

            analysis_results[metric] = metric_results

            # Format the plot
            ax.set_xlabel(f"{metric}")
            ax.set_ylabel("P(X ≥ x)")
            # We'll already write the title in the paper, let's not repeat it here
            # ax.set_title(f"{metric} - Power Law Analysis")
            if plot_count > 0:
                ax.legend(fontsize=8)
            ax.grid(True, alpha=0.3)

            if plot_count > 0:
                successful_analyses += 1

        except Exception as e:
            logger.exception(f"Error processing metric {metric}")
            # Show error on plot
            if i < len(metrics):
                row, col = i // ncols, i % ncols
                axs[row, col].text(
                    0.5,
                    0.5,
                    f"Error analyzing\n{metric}",
                    ha="center",
                    va="center",
                    transform=axs[row, col].transAxes,
                )
                axs[row, col].set_title(f"{metric} - Error")

    # Remove empty subplots
    for i in range(len(metrics), nrows * ncols):
        row, col = i // ncols, i % ncols
        fig.delaxes(axs[row, col])

    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches="tight")
    plt.close()  # Use plt.close() instead of plt.show() for non-interactive mode

    # Save CSV results
    if csv_results:
        results_df = pd.DataFrame(csv_results)

        # Add interpretation columns
        results_df["alpha_interpretation"] = results_df["alpha"].apply(
            lambda x: (
                "scale-free"
                if 2 <= x <= 3
                else (
                    "super-linear"
                    if 1 < x < 2
                    else (
                        "linear"
                        if np.isclose(x, 1, atol=0.1)
                        else (
                            "sub-linear"
                            if x < 1
                            else "steep decline" if x > 3 else "unknown"
                        )
                    )
                )
            )
        )

        results_df["best_fit"] = results_df.apply(
            lambda row: (
                "exponential"
                if row["exponential_preferred"] and row["p_vs_exponential"] > 0.05
                else (
                    "lognormal"
                    if row["lognormal_preferred"] and row["p_vs_lognormal"] > 0.05
                    else "power_law" if row["powerlaw_plausible"] else "inconclusive"
                )
            ),
            axis=1,
        )

        # Round numerical columns
        numeric_cols = [
            "alpha",
            "xmin",
            "sigma",
            "R_vs_exponential",
            "p_vs_exponential",
            "R_vs_lognormal",
            "p_vs_lognormal",
        ]
        for col in numeric_cols:
            if col in results_df.columns:
                results_df[col] = results_df[col].round(6)

        # Save to CSV
        csv_file = (
            Path(output_file).parent.parent
            / "tables"
            / (Path(output_file).stem + "_results.csv")
        )
        results_df.to_csv(csv_file, index=False)
        logger.info(f"💾 Scale-free analysis results saved to {csv_file}")

        # Log summary
        logger.info("📊 Scale-free analysis summary:")
        best_fit_counts = results_df["best_fit"].value_counts()
        for fit_type, count in best_fit_counts.items():
            logger.info(f"  • {fit_type}: {count} cases")
    else:
        results_df = None
        logger.warning("No successful analyses to save")

    logger.info(f"Successfully analyzed {successful_analyses}/{len(metrics)} metrics")
    logger.info(f"Scale-free analysis plots saved to {output_file}")

    # Print summary of results
    print_scale_free_summary(analysis_results)

    return analysis_results, results_df


def print_scale_free_summary(analysis_results):
    """Print a detailed summary of the scale-free analysis results."""
    print("\n" + "=" * 80)
    print("SCALE-FREE ANALYSIS SUMMARY")
    print("=" * 80)

    total_analyses = 0
    scale_free_count = 0

    for metric, results in analysis_results.items():
        if not results:
            continue

        print(f"\n{metric.upper()}:")
        print("-" * 40)

        for conv_type, res in results.items():
            total_analyses += 1

            print(f"  {conv_type}:")
            print(
                f"    Power law exponent (α): {res['alpha']:.3f} ± {res['sigma']:.3f}"
            )
            print(f"    Lower bound (xmin): {res['xmin']:.3f}")
            print(f"    Data points in tail: {res['n_tail']}/{res['n_points']}")

            # Interpret comparisons
            if not np.isnan(res.get("p_exp", np.nan)):
                if res["p_exp"] < 0.05:
                    exp_vs_pl = "Power law" if res["R_exp"] > 0 else "Exponential"
                else:
                    exp_vs_pl = "Inconclusive"
                print(
                    f"    vs Exponential: {exp_vs_pl} (R={res['R_exp']:.3f}, p={res['p_exp']:.3f})"
                )

            if not np.isnan(res.get("p_lognorm", np.nan)):
                if res["p_lognorm"] < 0.05:
                    lognorm_vs_pl = "Power law" if res["R_lognorm"] > 0 else "Lognormal"
                else:
                    lognorm_vs_pl = "Inconclusive"
                print(
                    f"    vs Lognormal: {lognorm_vs_pl} (R={res['R_lognorm']:.3f}, p={res['p_lognorm']:.3f})"
                )

            # Scale-free assessment
            alpha = res["alpha"]
            if 2 <= alpha <= 3:
                scale_free = "Likely scale-free"
                scale_free_count += 1
            elif 1 < alpha < 4:
                scale_free = "Possibly scale-free"
            else:
                scale_free = "Unlikely scale-free"
            print(f"    Assessment: {scale_free}")

    print(f"\n" + "=" * 80)
    print(f"OVERALL SUMMARY:")
    print(f"Total metric-type combinations analyzed: {total_analyses}")
    print(f"Likely scale-free distributions: {scale_free_count}")
    print(
        f"Percentage likely scale-free: {scale_free_count/total_analyses*100:.1f}%"
        if total_analyses > 0
        else "No analyses completed"
    )
    print("=" * 80)


def generate_all_scale_free_plots(dataset_config=None):
    """
    Generate scale-free analysis plots for all turn types and roles.

    Args:
        dataset_config: Dict with dataset configuration containing 'dataset_name' and 'use_reduced'
    """
    logger.info("Starting scale-free analysis plot generation...")

    # Load data
    _, pandas_dataset_exploded = load_and_prepare_dataset(dataset_config)

    # Dynamically discover available metrics from the dataset
    turn_metrics = get_available_turn_metrics(pandas_dataset_exploded)

    # Ensure output directories exist
    ensure_output_dirs()

    # Disabled - we only care about user for now
    # # Generate plots for all turns
    # logger.info("Generating scale-free analysis for all turns...")
    # scale_free_results, results_df_all = plot_scale_free_analysis(
    #     pandas_dataset_exploded,
    #     turn_metrics,
    #     output_file="figures/scale_free_analysis_all_turns.pdf",
    # )
    scale_free_results, results_df_all = None, None

    # Generate plots for user turns only
    logger.info("Generating scale-free analysis for user turns...")
    scale_free_results_user, results_df_user = plot_scale_free_analysis(
        pandas_dataset_exploded,
        turn_metrics,
        output_file="figures/scale_free_analysis_user_turns.pdf",
        filter_role="user",
    )

    # # Generate plots for assistant turns only
    # logger.info("Generating scale-free analysis for assistant turns...")
    # scale_free_results_assistant, results_df_assistant = plot_scale_free_analysis(
    #     pandas_dataset_exploded,
    #     turn_metrics,
    #     output_file="figures/scale_free_analysis_assistant_turns.pdf",
    #     filter_role="assistant",
    # )
    scale_free_results_assistant, results_df_assistant = None, None

    logger.info("Scale-free analysis plot generation completed!")

    # Log CSV summary
    csv_files_generated = []
    if results_df_all is not None:
        csv_files_generated.append("figures/scale_free_analysis_all_turns_results.csv")
    if results_df_user is not None:
        csv_files_generated.append("figures/scale_free_analysis_user_turns_results.csv")
    if results_df_assistant is not None:
        csv_files_generated.append(
            "figures/scale_free_analysis_assistant_turns_results.csv"
        )

    logger.info(f"Generated {len(csv_files_generated)} CSV result files")

    return {
        "all_turns": (scale_free_results, results_df_all),
        "user_turns": (scale_free_results_user, results_df_user),
        "assistant_turns": (scale_free_results_assistant, results_df_assistant),
    }
