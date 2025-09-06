#!/usr/bin/env python3
"""
Generate temporal analysis plots showing how complexity scores evolve over time.

This module creates scatter plots and time series visualizations showing:
1. How complexity metrics change over time
2. Differences between user and assistant message patterns
3. Temporal trends in conversation complexity
4. Statistical significance testing for temporal patterns
"""

import argparse
import pandas as pd
import matplotlib

matplotlib.use("Agg")  # Use non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os
from datetime import datetime, timedelta
import warnings

warnings.filterwarnings("ignore")
from scipy import stats
from scipy.stats import kruskal, mannwhitneyu
from statsmodels.stats.multitest import fdrcorrection

from .utils import (
    load_and_prepare_dataset,
    ensure_output_dirs,
    setup_plot_style,
    clean_metric_values,
    get_available_turn_metrics,
    PLOT_PALETTE,
    PLOT_COLORS,
    logger,
)


def prepare_temporal_data(pandas_dataset_exploded):
    """
    Prepare data for temporal analysis by cleaning and filtering.

    Args:
        pandas_dataset_exploded: DataFrame with exploded conversation data

    Returns:
        DataFrame: Cleaned temporal data with datetime index
    """
    logger.info("Preparing temporal data...")

    # Create a copy to avoid modifying original
    df = pandas_dataset_exploded.copy()

    # Convert timestamp to datetime if not already
    df["timestamp"] = pd.to_datetime(df["timestamp"])

    # Filter out invalid timestamps (like 1970 epoch issues)
    min_valid_date = datetime(2020, 1, 1)  # Assume data is from 2020 onwards
    max_valid_date = datetime.now() + timedelta(days=1)  # Up to tomorrow

    initial_count = len(df)
    df = df[(df["timestamp"] >= min_valid_date) & (df["timestamp"] <= max_valid_date)]
    filtered_count = len(df)

    logger.info(f"Filtered {initial_count - filtered_count} invalid timestamps")
    logger.info(f"Using {filtered_count} records for temporal analysis")

    # Add time-based features for analysis
    df["date"] = df["timestamp"].dt.date
    df["day_of_week"] = df["timestamp"].dt.dayofweek
    df["month"] = df["timestamp"].dt.month

    return df


def plot_complexity_over_time(df, metrics, output_dir="figures"):
    """
    Create scatter plots showing complexity metrics over time.

    Args:
        df: DataFrame with temporal data
        metrics: List of metric column names to plot
        output_dir: Directory to save plots
    """
    logger.info("Generating complexity over time plots...")

    # Set up the plot style
    setup_plot_style()

    # Create subplots for each metric
    n_metrics = len(metrics)
    fig, axes = plt.subplots(n_metrics, 1, figsize=(14, 6 * n_metrics))
    if n_metrics == 1:
        axes = [axes]

    # Color mapping for roles
    role_colors = {"user": PLOT_COLORS[0], "assistant": PLOT_COLORS[1]}

    for i, metric in enumerate(metrics):
        ax = axes[i]

        # Get clean metric name for display
        display_metric = metric.replace("turn.turn_metrics.", "")

        # Plot by role
        for role in ["user", "assistant"]:
            role_data = df[df["turn.role"] == role]
            if len(role_data) > 0:
                ax.scatter(
                    role_data["timestamp"],
                    role_data[metric],
                    alpha=0.6,
                    s=30,
                    color=role_colors[role],
                    label=f"{role.capitalize()} messages",
                    edgecolors="white",
                    linewidth=0.5,
                )

        # Customize the subplot
        ax.set_xlabel("Time")
        ax.set_ylabel(display_metric.replace("_", " ").title())
        # We'll already write the title in the paper, let's not repeat it here
        # ax.set_title(f'{display_metric.replace("_", " ").title()} Over Time')
        ax.legend()
        ax.grid(True, alpha=0.3)

        # Format x-axis for better readability
        ax.tick_params(axis="x", rotation=45)

    plt.tight_layout()

    # Save the plot
    filename = f"{output_dir}/temporal_complexity_scatter.pdf"
    plt.savefig(filename, dpi=300, bbox_inches="tight")
    logger.info(f"Complexity scatter plot saved to {filename}")

    plt.close()


def plot_temporal_trends(df, metrics, output_dir="figures"):
    """
    Create trend lines showing complexity evolution over time.
    Generates three separate charts: user, assistant, and both combined.

    Args:
        df: DataFrame with temporal data
        metrics: List of metric column names to plot
        output_dir: Directory to save plots
    """
    logger.info("Generating temporal trend plots...")

    setup_plot_style()

    # Create daily aggregations
    daily_data = []
    for role in ["user", "assistant"]:
        role_data = df[df["turn.role"] == role]
        if len(role_data) > 0:
            daily_role_stats = (
                role_data.groupby("date")[metrics]
                .agg(["mean", "std", "count"])
                .reset_index()
            )
            daily_role_stats["role"] = role
            daily_data.append(daily_role_stats)

    if not daily_data:
        logger.warning("No daily data available for temporal trends")
        return

    daily_stats = pd.concat(daily_data, ignore_index=True)
    daily_stats["date"] = pd.to_datetime(daily_stats["date"])

    role_colors = {"user": PLOT_COLORS[0], "assistant": PLOT_COLORS[1]}

    # Ensure temporal output directory exists
    temporal_output_dir = f"{output_dir}/temporal"
    os.makedirs(temporal_output_dir, exist_ok=True)

    # Helper function to create individual metric plots
    def create_metric_plot(metric, role_filter, title_suffix, filename_suffix):
        """Create a single plot for one metric"""
        fig, ax = plt.subplots(1, 1, figsize=(12, 4))

        display_metric = metric.replace("turn.turn_metrics.", "")

        if role_filter == "both":  # Combined chart
            roles_to_plot = ["user", "assistant"]
        else:  # Single role chart
            roles_to_plot = [role_filter]

        for role in roles_to_plot:
            role_data = daily_stats[daily_stats["role"] == role].copy()
            if len(role_data) > 0:
                role_data = role_data.sort_values("date")
                mean_values = role_data[(metric, "mean")]
                std_values = role_data[(metric, "std")]

                ax.plot(
                    role_data["date"],
                    mean_values,
                    color=role_colors[role],
                    linewidth=2,
                    label=f"{role.capitalize()} (daily mean)",
                    marker="o",
                    markersize=4,
                )

                # Confidence band (add like in temporal_toxicity.py)
                ax.fill_between(
                    role_data["date"],
                    mean_values - std_values,
                    mean_values + std_values,
                    alpha=0.2,
                    color=role_colors[role],
                )

        # Customize plot
        ax.set_xlabel("Date")
        ax.set_ylabel(f'Daily Mean {display_metric.replace("_", " ").title()}')
        # We'll already write the title in the paper, let's not repeat it here
        # ax.set_title(f'{display_metric.replace("_", " ").title()} Trends Over Time {title_suffix}')
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.tick_params(axis="x", rotation=45)

        plt.tight_layout()

        # Save individual plot
        safe_metric_name = display_metric.replace("/", "_").replace(" ", "_")
        filename = f"{temporal_output_dir}/temporal_trends_{safe_metric_name}_{filename_suffix}.pdf"
        plt.savefig(filename, dpi=300, bbox_inches="tight")
        logger.info(f"Temporal trend plot saved to {filename}")
        plt.close()

        return filename

    # Generate individual plots for each metric and role combination
    plot_configs = [
        ("user", "(User Messages)", "user"),
        ("assistant", "(Assistant Messages)", "assistant"),
        ("both", "(Combined)", "combined"),
    ]

    generated_files = []
    for role_filter, title_suffix, filename_suffix in plot_configs:
        logger.info(f"Generating temporal trends for {role_filter} messages...")
        for metric in metrics:
            try:
                filename = create_metric_plot(
                    metric, role_filter, title_suffix, filename_suffix
                )
                generated_files.append(filename)
            except Exception as e:
                logger.error(f"Error generating plot for {metric} ({role_filter}): {e}")

    logger.info(
        f"Generated {len(generated_files)} individual temporal trend plots in {temporal_output_dir}"
    )

    return generated_files


def plot_conversation_type_temporal_distribution(df, output_dir="figures"):
    """
    Create violin plots showing the temporal distribution of each conversation type.
    Time on X-axis, density on Y-axis.

    Args:
        df: DataFrame with temporal data containing 'type' and 'timestamp' columns
        output_dir: Directory to save plots
    """
    logger.info("Generating conversation type temporal distribution plots...")

    setup_plot_style()

    # Filter to conversation-level data (avoid duplicate counts from turn-level data)
    conv_df = df.drop_duplicates(subset=["conversation_hash"])

    # Convert timestamp to datetime for better handling
    conv_df = conv_df.copy()
    conv_df["timestamp"] = pd.to_datetime(conv_df["timestamp"])

    # Get unique conversation types
    conv_types = sorted(conv_df["type"].unique())

    # Create subplots
    fig, axes = plt.subplots(3, 1, figsize=(14, 10))

    # Color mapping for conversation types
    type_colors = PLOT_PALETTE

    for i, conv_type in enumerate(conv_types):
        ax = axes[i]

        # Get data for this conversation type
        type_data = conv_df[conv_df["type"] == conv_type]

        if len(type_data) > 0:
            # Create horizontal violin plot using seaborn for better control
            sns.violinplot(
                data=type_data,
                x="timestamp",
                y=None,  # No y variable, just distribution along x
                ax=ax,
                color=type_colors.get(conv_type, PLOT_COLORS[i]),
                alpha=0.7,
                inner="quartile",
            )

            # Customize the subplot
            ax.set_ylabel("Density")
            # We'll already write the title in the paper, let's not repeat it here
            # ax.set_title(f'{conv_type.replace("_", " ").title()} (n={len(type_data):,})')

            # Only show x-axis labels on the bottom plot
            if i < len(conv_types) - 1:
                ax.set_xlabel("")
                ax.set_xticklabels([])
            else:
                ax.set_xlabel("Time")
                ax.tick_params(axis="x", rotation=45)

            # Add grid
            ax.grid(True, alpha=0.3)

            # Remove y-ticks since it's just density
            ax.set_yticks([])

    # plt.suptitle('Temporal Distribution by Conversation Type', fontsize=16, y=0.95) # Remove super title for clarity
    plt.tight_layout()

    # Save the plot
    filename = f"{output_dir}/conversation_type_temporal_distribution.pdf"
    plt.savefig(filename, dpi=300, bbox_inches="tight")
    logger.info(f"Conversation type temporal distribution plot saved to {filename}")

    plt.close()


def generate_temporal_analysis_plots(
    dataset_config=None,
    metrics=None,
    time_range=None,
    include_toxicity=True,
    use_daily_means_for_stats=False,
):
    """
    Generate all temporal analysis plots.

    Args:
        dataset_config: Dict with dataset configuration containing 'dataset_name' and 'filter_datasets'
        metrics: List of metrics to analyze (default: subset of common metrics)
        time_range: Time range filter (not implemented yet, for future use)
        include_toxicity: Whether to generate toxicity plots (default: True)
        use_daily_means_for_stats: Whether to use daily means for statistical tests (default: False, use all data)
    """
    logger.info("Starting temporal analysis plot generation...")

    # Load and prepare data
    pandas_dataset, pandas_dataset_exploded = load_and_prepare_dataset(dataset_config)
    df = prepare_temporal_data(pandas_dataset_exploded)

    # Default metrics if none provided
    if metrics is None:
        # Dynamically discover available metrics from the dataset
        available_metric_names = get_available_turn_metrics(pandas_dataset_exploded)
        available_metrics = [
            f"turn.turn_metrics.{metric}" for metric in available_metric_names
        ]
        logger.info(
            f"Available metrics for temporal analysis: {available_metric_names}, all dataset columns: {df.columns.tolist()}"
        )
        # Filter to only include metrics that exist in the data
        metrics = [m for m in available_metrics if m in df.columns]

    # Clean the data for each metric and filter out problematic rows
    initial_count = len(df)
    valid_mask = pd.Series(True, index=df.index)

    cleaned_metrics = []
    for metric in metrics:
        try:
            cleaned_values = clean_metric_values(
                df[metric],
                metric_name=metric.replace("turn.turn_metrics.", ""),
                analysis_type="general",
            )
            # Update mask to include only rows with valid values for this metric
            metric_mask = df[metric].isin(cleaned_values)
            valid_mask = valid_mask & metric_mask
            cleaned_metrics.append(metric)
        except ValueError as e:
            logger.warning(f"Excluding metric {metric} from temporal analysis: {e}")

    # Apply the mask to get clean data
    df = df[valid_mask].copy()
    metrics = cleaned_metrics
    final_count = len(df)

    logger.info(f"Removed {initial_count - final_count} rows with problematic values")
    logger.info(
        f"Analyzing metrics: {[m.replace('turn.turn_metrics.', '') for m in metrics]}"
    )

    # Ensure output directory exists
    ensure_output_dirs()

    # Generate different types of temporal plots
    plot_complexity_over_time(df, metrics)
    plot_temporal_trends(df, metrics)
    plot_conversation_type_temporal_distribution(df)

    # Generate toxicity plots if requested
    if include_toxicity:
        # Import here to avoid circular dependencies
        from .temporal_toxicity import generate_temporal_toxicity_analysis

        toxicity_cols = [col for col in df.columns if "toxicities." in col]
        if toxicity_cols:
            logger.info("Generating toxicity temporal analysis...")
            # Pass the daily means parameter to toxicity analysis
            generate_temporal_toxicity_analysis(
                dataset_config, use_daily_means_for_stats=use_daily_means_for_stats
            )
        else:
            logger.warning("Toxicity data not found, skipping toxicity plots")

    # Also plot all metrics as subplots (2 columns, shared date axis)
    plot_all_temporal_trends(df, metrics, output_dir="figures")

    logger.info("Temporal analysis plots generation completed!")


def test_temporal_toxicity_significance(df, output_dir="tables", use_daily_means=False):
    """
    Perform statistical significance tests for temporal toxicity patterns.
    Stores all month-pair stats as rows (no June split).
    """
    import os
    import time
    import numpy as np
    import pandas as pd
    from scipy.stats import kruskal, mannwhitneyu
    from statsmodels.stats.multitest import fdrcorrection
    from .utils import (
        load_and_prepare_dataset,
        ensure_output_dirs,
        setup_plot_style,
        clean_metric_values,
        get_available_turn_metrics,
        PLOT_PALETTE,
        PLOT_COLORS,
        logger,
    )

    start_time = time.time()
    logger.info("=== STARTING TEMPORAL TOXICITY STATISTICAL ANALYSIS ===")
    os.makedirs(output_dir, exist_ok=True)
    toxicity_cols = [col for col in df.columns if "turn.toxicities." in col]
    if not toxicity_cols:
        logger.warning("No toxicity data found for statistical analysis")
        return
    logger.info(
        f"Found {len(toxicity_cols)} toxicity metrics: {[c.replace('turn.toxicities.', '') for c in toxicity_cols]}"
    )
    logger.info(f"Total dataset size: {len(df):,} rows")
    logger.info(f"Using daily aggregation: {use_daily_means}")
    logger.info("Dataset filtering handled at CLI level")
    df = df.copy()
    df["month"] = df["timestamp"].dt.to_period("M")
    df["year_month"] = df["timestamp"].dt.strftime("%Y-%m")
    logger.info("Analyzing all month-pair comparisons for toxicity trends...")

    def fast_cliffs_delta(x, y):
        n1, n2 = len(x), len(y)
        if n1 == 0 or n2 == 0:
            return np.nan
        greater = np.sum(x[:, None] > y[None, :])
        less = np.sum(x[:, None] < y[None, :])
        return (greater - less) / (n1 * n2)

    month_pair_results = []
    for metric in toxicity_cols:
        metric_name = metric.replace("turn.toxicities.", "")
        clean_mask = (df[metric].notna()) & (df[metric] >= 0)
        clean_data = df[clean_mask].copy()
        if len(clean_data) < 100:
            logger.warning(
                f"  ❌ Insufficient data for {metric_name}: {len(clean_data)} samples (need ≥100)"
            )
            continue
        for role in ["user", "assistant"]:
            role_data = clean_data[clean_data["turn.role"] == role].copy()
            if len(role_data) < 50:
                logger.warning(
                    f"    ❌ Insufficient {role} data: {len(role_data)} samples"
                )
                continue
            monthly_groups = {}
            for month_str, group in role_data.groupby("year_month"):
                month_data = group[metric].values
                month_data = month_data[np.isfinite(month_data)]
                if len(month_data) >= 10:
                    monthly_groups[month_str] = month_data
            if len(monthly_groups) < 2:
                logger.warning(f"    ❌ Need at least 2 months with sufficient data")
                continue
            if len(monthly_groups) >= 3:
                month_values = list(monthly_groups.values())
                kw_stat, kw_pvalue = kruskal(*month_values)
            else:
                kw_stat, kw_pvalue = np.nan, np.nan
            month_names = sorted(monthly_groups.keys())
            for i, month_a in enumerate(month_names):
                for j, month_b in enumerate(month_names):
                    if i < j:
                        data_a = monthly_groups[month_a]
                        data_b = monthly_groups[month_b]
                        mw_stat, mw_pvalue = mannwhitneyu(
                            data_a, data_b, alternative="two-sided"
                        )
                        cliff_delta = fast_cliffs_delta(data_a, data_b)
                        mean_a, std_a = np.mean(data_a), np.std(data_a)
                        mean_b, std_b = np.mean(data_b), np.std(data_b)
                        median_a, median_b = np.median(data_a), np.median(data_b)
                        month_pair_results.append(
                            {
                                "metric": metric_name,
                                "role": role,
                                "month_a": month_a,
                                "month_b": month_b,
                                "mann_whitney_stat": mw_stat,
                                "mann_whitney_pvalue": mw_pvalue,
                                "cliffs_delta": cliff_delta,
                                "month_a_mean": mean_a,
                                "month_a_std": std_a,
                                "month_a_median": median_a,
                                "month_a_n": len(data_a),
                                "month_b_mean": mean_b,
                                "month_b_std": std_b,
                                "month_b_median": median_b,
                                "month_b_n": len(data_b),
                                "mean_difference": mean_b - mean_a,
                                "kruskal_wallis_stat": kw_stat,
                                "kruskal_wallis_pvalue": kw_pvalue,
                                "total_months_available": len(monthly_groups),
                            }
                        )
    if not month_pair_results:
        logger.error("No month-pair comparisons completed successfully")
        return None, None
    results_df = pd.DataFrame(month_pair_results)
    # FDR correction
    pvalues = results_df["mann_whitney_pvalue"].dropna()
    if len(pvalues) > 0:
        rejected, corrected = fdrcorrection(pvalues)
        results_df.loc[
            results_df["mann_whitney_pvalue"].notna(), "mann_whitney_pvalue_fdr"
        ] = corrected
        results_df.loc[results_df["mann_whitney_pvalue"].notna(), "mw_significant"] = (
            rejected
        )

    def interpret_cliffs_delta(delta):
        if pd.isna(delta):
            return "unknown"
        delta = abs(delta)
        if delta < 0.147:
            return "negligible"
        elif delta < 0.33:
            return "small"
        elif delta < 0.474:
            return "medium"
        else:
            return "large"

    results_df["effect_size_interpretation"] = results_df["cliffs_delta"].apply(
        interpret_cliffs_delta
    )
    numeric_cols = results_df.select_dtypes(include=[np.number]).columns
    results_df[numeric_cols] = results_df[numeric_cols].round(6)
    output_file = f"{output_dir}/temporal_toxicity_month_pair_tests.csv"
    results_df.to_csv(output_file, index=False)
    logger.info(f"💾 Month-pair statistical test results saved to {output_file}")
    # Summary
    summary_results = []
    for role in ["user", "assistant"]:
        role_results = results_df[results_df["role"] == role]
        for metric in role_results["metric"].unique():
            metric_results = role_results[role_results["metric"] == metric]
            if len(metric_results) > 0:
                summary_results.append(
                    {
                        "role": role,
                        "metric": metric,
                        "total_month_pairs_tested": len(metric_results),
                        "significant_pairs_count": (
                            metric_results["mw_significant"].sum()
                            if "mw_significant" in metric_results.columns
                            else 0
                        ),
                        "large_effect_sizes": (
                            metric_results["effect_size_interpretation"] == "large"
                        ).sum(),
                        "medium_effect_sizes": (
                            metric_results["effect_size_interpretation"] == "medium"
                        ).sum(),
                        "small_effect_sizes": (
                            metric_results["effect_size_interpretation"] == "small"
                        ).sum(),
                        "avg_effect_size": metric_results["cliffs_delta"].abs().mean(),
                        "max_effect_size": metric_results["cliffs_delta"].abs().max(),
                        "months_available": (
                            metric_results["total_months_available"].iloc[0]
                            if len(metric_results) > 0
                            else 0
                        ),
                    }
                )
    summary_df = pd.DataFrame(summary_results)
    summary_df = summary_df.round(6)
    summary_file = f"{output_dir}/temporal_toxicity_month_pair_summary.csv"
    summary_df.to_csv(summary_file, index=False)
    logger.info(f"💾 Month-pair summary statistics saved to {summary_file}")
    logger.info("🎉 TEMPORAL TOXICITY MONTH-PAIR ANALYSIS COMPLETED!")
    return results_df, summary_df


def plot_kruskal_wallis_matrix(results_df, output_dir="figures"):
    """
    Create matrix plots showing pairwise month-to-month comparisons for toxicity metrics.

    Args:
        results_df: DataFrame with statistical test results
        output_dir: Directory to save the plot
    """
    logger.info("📊 Generating month-to-month comparison matrix plots...")

    if results_df is None or len(results_df) == 0:
        logger.warning("No results data available for matrix plot")
        return

    setup_plot_style()

    # We need to go back to the original data to perform pairwise month comparisons
    # This function will be called from within test_temporal_toxicity_significance
    # So we need access to the cleaned data - let's make this a nested function instead
    logger.warning(
        "Month-to-month matrix plot requires access to original data - will be generated within main analysis function"
    )
    return None


def plot_monthly_pairwise_matrix(clean_data, metric, role, output_dir="figures"):
    """
    Create a matrix plot showing pairwise Mann-Whitney U test results between months.
    This is part of the TOXICITY analysis pipeline.

    Args:
        clean_data: DataFrame with clean temporal data
        metric: Toxicity metric column name
        role: Role ('user' or 'assistant')
        output_dir: Directory to save plots
    """
    from scipy.stats import mannwhitneyu

    # Get role-specific data
    role_data = clean_data[clean_data["turn.role"] == role].copy()

    if len(role_data) < 100:
        logger.warning(
            f"Insufficient data for {role} {metric} monthly matrix: {len(role_data)} samples"
        )
        return None

    # Group by month and filter months with sufficient data
    monthly_groups = {}
    for month, group in role_data.groupby("year_month"):
        if len(group) >= 20:  # At least 20 samples per month
            monthly_groups[month] = group[metric].values

    if len(monthly_groups) < 3:
        logger.warning(
            f"Too few months with sufficient data for {role} {metric}: {len(monthly_groups)}"
        )
        return None

    months = sorted(monthly_groups.keys())
    n_months = len(months)

    logger.info(
        f"    Creating {n_months}x{n_months} pairwise matrix for {role} {metric}"
    )

    # Initialize matrices for p-values and effect sizes
    p_matrix = np.full((n_months, n_months), np.nan)
    effect_matrix = np.full((n_months, n_months), np.nan)

    # Perform pairwise comparisons
    for i, month1 in enumerate(months):
        for j, month2 in enumerate(months):
            if i == j:
                p_matrix[i, j] = 1.0  # Same month comparison
                effect_matrix[i, j] = 0.0
            elif i < j:  # Only compute upper triangle
                data1 = monthly_groups[month1]
                data2 = monthly_groups[month2]

                # Mann-Whitney U test
                _, p_val = mannwhitneyu(data1, data2, alternative="two-sided")

                # Calculate Cliff's delta (proper non-parametric effect size)
                def cliffs_delta_monthly(x, y):
                    """Calculate Cliff's delta for monthly comparisons"""
                    n1, n2 = len(x), len(y)
                    if n1 == 0 or n2 == 0:
                        return np.nan

                    # Count pairs where x > y, x < y
                    greater = np.sum(x[:, None] > y[None, :])
                    less = np.sum(x[:, None] < y[None, :])

                    return (greater - less) / (n1 * n2)

                effect_size = cliffs_delta_monthly(data1, data2)

                p_matrix[i, j] = p_val
                effect_matrix[i, j] = effect_size

                # Mirror to lower triangle
                p_matrix[j, i] = p_val
                effect_matrix[j, i] = -effect_size  # Reverse sign for symmetry

    # Create the plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))

    # Plot 1: P-values matrix (negative log scale)
    p_log = -np.log10(np.clip(p_matrix, 1e-16, 1.0))
    im1 = ax1.imshow(p_log, cmap="YlOrRd", aspect="equal")

    # Add colorbar for p-values
    cbar1 = plt.colorbar(im1, ax=ax1, shrink=0.8)
    cbar1.set_label("-log10(p-value)", rotation=270, labelpad=20)

    # Add significance threshold lines
    sig_05_val = -np.log10(0.05)
    sig_01_val = -np.log10(0.01)
    if sig_05_val <= np.nanmax(p_log):
        cbar1.ax.axhline(y=sig_05_val, color="blue", linestyle="--", alpha=0.7)
    if sig_01_val <= np.nanmax(p_log):
        cbar1.ax.axhline(y=sig_01_val, color="red", linestyle="--", alpha=0.7)

    # Annotate significant comparisons
    for i in range(n_months):
        for j in range(n_months):
            if not np.isnan(p_matrix[i, j]) and p_matrix[i, j] < 0.05:
                marker = (
                    "***"
                    if p_matrix[i, j] < 0.001
                    else "**" if p_matrix[i, j] < 0.01 else "*"
                )
                ax1.text(
                    j,
                    i,
                    marker,
                    ha="center",
                    va="center",
                    color="white" if p_log[i, j] > 2 else "black",
                    fontsize=10,
                    fontweight="bold",
                )

    # Set ticks and labels for p-value plot
    ax1.set_xticks(range(n_months))
    ax1.set_yticks(range(n_months))
    ax1.set_xticklabels(
        [m[:7] for m in months], rotation=45, ha="right"
    )  # Show YYYY-MM
    ax1.set_yticklabels([m[:7] for m in months])
    ax1.set_title(
        f'P-values: Month-to-Month Comparisons\n{role.title()} {metric.replace("turn.toxicities.", "").replace("_", " ").title()}'
    )
    ax1.set_xlabel("Month")
    ax1.set_ylabel("Month")
    ax1.grid(False)  # Disable grid lines

    # Plot 2: Effect sizes matrix
    vmax = max(abs(np.nanmin(effect_matrix)), abs(np.nanmax(effect_matrix)))
    im2 = ax2.imshow(
        effect_matrix, cmap="RdBu_r", aspect="equal", vmin=-vmax, vmax=vmax
    )

    # Add colorbar for effect sizes
    cbar2 = plt.colorbar(im2, ax=ax2, shrink=0.8)
    cbar2.set_label("Cliff's Delta Effect Size", rotation=270, labelpad=20)

    # Annotate effect sizes
    for i in range(n_months):
        for j in range(n_months):
            if not np.isnan(effect_matrix[i, j]):
                value = effect_matrix[i, j]
                color = "white" if abs(value) > vmax * 0.5 else "black"
                ax2.text(
                    j,
                    i,
                    f"{value:.2f}",
                    ha="center",
                    va="center",
                    color=color,
                    fontsize=8,
                )

    # Set ticks and labels for effect size plot
    ax2.set_xticks(range(n_months))
    ax2.set_yticks(range(n_months))
    ax2.set_xticklabels([m[:7] for m in months], rotation=45, ha="right")
    ax2.set_yticklabels([m[:7] for m in months])
    ax2.set_title(
        f'Effect Sizes: Month-to-Month Comparisons\n{role.title()} {metric.replace("turn.toxicities.", "").replace("_", " ").title()}'
    )
    ax2.set_xlabel("Month")
    ax2.set_ylabel("Month")
    ax2.grid(False)  # Disable grid lines

    plt.tight_layout()

    # Save the plot
    metric_name = metric.replace("turn.toxicities.", "")
    filename = f"{output_dir}/monthly_pairwise_matrix_{role}_{metric_name}.pdf"
    plt.savefig(filename, dpi=300, bbox_inches="tight")
    logger.info(f"    💾 Monthly pairwise matrix saved to {filename}")

    plt.close()

    # Return summary stats
    n_comparisons = n_months * (n_months - 1) // 2  # Upper triangle only
    n_significant = np.sum(p_matrix[np.triu_indices(n_months, k=1)] < 0.05)

    return {
        "n_months": n_months,
        "n_comparisons": n_comparisons,
        "n_significant": n_significant,
        "months": months,
    }


def plot_all_temporal_trends(df, metrics, output_dir="figures", filter_role=None):
    """
    Plot all metrics as subplots (3 columns), sharing the date axis on the bottom row only.
    Shows mean±std, per-metric KDE (gray), and repeats for user, assistant, and combined.
    The title is shown below, y axis label is disabled, and date is formatted as YYYY-MM.
    """
    import matplotlib.pyplot as plt
    import numpy as np
    import seaborn as sns
    import matplotlib.dates as mdates
    from datetime import datetime

    setup_plot_style()
    roles_to_plot = ["user", "assistant"] if filter_role is None else [filter_role]
    for role in roles_to_plot + ([None] if filter_role is None else []):
        if role is not None:
            data = df[df["turn.role"] == role]
            suffix = f"_{role}"
        else:
            data = df
            suffix = "_combined"
        n_metrics = len(metrics)
        ncols = 2
        nrows = int(np.ceil(n_metrics / ncols))
        fig, axs = plt.subplots(nrows, ncols, figsize=(16, 3 * nrows), sharex=True)
        axs = axs.flatten()
        for i, metric in enumerate(metrics):
            ax = axs[i]
            display_metric = metric.replace("turn.turn_metrics.", "")
            # Daily mean and std
            daily = data.groupby("date")[metric].agg(["mean", "std"]).reset_index()
            ax.plot(
                daily["date"], daily["mean"], color=PLOT_COLORS[0], label="Mean", linewidth=2
            )
            ax.fill_between(
                daily["date"],
                daily["mean"] - daily["std"],
                daily["mean"] + daily["std"],
                alpha=0.2,
                color=PLOT_COLORS[0],
            )
            # Disable KDE because it's not working
            # # KDE (per-metric, gray, not over time)
            # metric_vals = data[metric].dropna()
            # if len(metric_vals) > 10:
            #     try:
            #         ax2 = ax.twinx()
            #         sns.kdeplot(metric_vals, ax=ax2, color='gray', fill=True, alpha=0.3, linewidth=1)
            #         ax2.set_yticks([])
            #         ax2.set_ylabel("")
            #     except Exception:
            #         pass
            # Remove y axis label
            ax.set_ylabel("")
            ax.grid(True, alpha=0.3)
            if i % ncols == 0:
                ax.legend()
            # Only show date xticks on bottom row
            if i < (nrows - 1) * ncols:
                ax.set_xlabel("")
                ax.set_xticklabels([])
            else:
                ax.set_xlabel("")
                ax.xaxis.set_major_locator(mdates.MonthLocator())
                ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
                for label in ax.get_xticklabels():
                    label.set_rotation(45)
                    label.set_ha("right")
            # Add the title below the plot
            ax.set_title(display_metric.replace('_', ' ').title(), loc='center', pad=20, fontsize=12)
            ax.title.set_position([.5, -0.25])
        for j in range(n_metrics, nrows * ncols):
            fig.delaxes(axs[j])
        plt.tight_layout()
        filename = f"{output_dir}/temporal_trends_all_metrics{suffix}.pdf"
        plt.savefig(filename, dpi=300, bbox_inches="tight")
        logger.info(f"All-metrics temporal trends plot saved to {filename}")
        plt.close()
