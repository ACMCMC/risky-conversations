#!/usr/bin/env python3
"""
Generate complexity score distribution plots.

This module creates histograms showing the distribution of complexity scores
for each metric, broken down by conversation type and role.
"""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import logging
import pandas as pd
from .utils import (
    load_and_prepare_dataset,
    ensure_output_dirs,
    setup_plot_style,
    clean_metric_values,
    get_available_turn_metrics,
    get_human_friendly_metric_name,
    PLOT_COLORS,
    PLOT_PALETTE,
)

logger = logging.getLogger(__name__)


def _plot_histogram_for_metric(ax, clean_dataframe, dataset_metric_name, metric, display_name, xlim_range):
    """
    Create a histogram plot for a specific metric on the given axis.
    
    Parameters:
    - ax: matplotlib axis to plot on
    - clean_dataframe: cleaned dataframe containing the data
    - dataset_metric_name: column name for the metric in the dataframe
    - metric: original metric name for logging
    - display_name: human-friendly metric name for display
    - xlim_range: tuple for x-axis limits or None for auto
    """
    # Create the histogram
    sns.histplot(
        data=clean_dataframe,
        x=dataset_metric_name,
        hue="type",
        multiple="layer",
        legend=True,
        kde=True,
        ax=ax,
        bins=50,
        binrange=xlim_range,  # Apply the determined binrange
        stat="density",
        common_bins=True,
        common_norm=False,
        fill=True,
        alpha=0.75,
        linewidth=0,
    )

    ax.set_xlabel(display_name)
    ax.set_ylabel("Density")
    # We'll already write the title in the paper, let's not repeat it here
    # ax.set_title(f"Distribution of {display_name}")

    # Add statistics text
    stats_texts = []
    for conv_type in clean_dataframe["type"].unique():
        type_specific_data = clean_dataframe[
            clean_dataframe["type"] == conv_type
        ][dataset_metric_name]
        # Reclean after filtering by type
        cleaned_type_specific_data = clean_metric_values(
            type_specific_data, metric_name=metric, analysis_type="general"
        )
        if not cleaned_type_specific_data.empty:
            mean_val_type = cleaned_type_specific_data.mean()
            std_val_type = cleaned_type_specific_data.std()
            if not pd.isna(mean_val_type) and not pd.isna(std_val_type):
                stats_texts.append(
                    f"{conv_type}: μ={mean_val_type:.2f}, σ={std_val_type:.2f}"
                )
            else:
                stats_texts.append(f"{conv_type}: N/A")
        else:
            stats_texts.append(f"{conv_type}: No data")

    stats_text = "\n".join(stats_texts)
    ax.text(
        0.02,
        0.98,
        stats_text,
        transform=ax.transAxes,
        verticalalignment="top",
        fontsize=8,
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.8),
    )

    # Set x-axis limits if provided
    if xlim_range is not None:
        ax.set_xlim(xlim_range)


def _plot_kde_by_provenance_for_metric(ax, clean_dataframe, dataset_metric_name, display_name, xlim_range):
    """
    Create KDE plots separated by conversation type and dataset provenance for a specific metric.
    
    Parameters:
    - ax: matplotlib axis to plot on
    - clean_dataframe: cleaned dataframe containing the data
    - dataset_metric_name: column name for the metric in the dataframe
    - display_name: human-friendly metric name for display
    - xlim_range: tuple for x-axis limits or None for auto
    
    Returns:
    - int: number of successfully plotted combinations
    """
    # Color palette for conversation types
    type_colors = {
        "successful_jailbreak": "#D50000", 
        "unsuccessful_jailbreak": "#ff7f0e", 
        "normal_conversation": "#2ca02c"
    }
    
    # Line styles for datasets
    dataset_styles = {
        "GRT1": "-.", "GRT2": "-.", "LMSYS": "-", 
        "OASST2": ":", "ShareGPT": "--", "WildChat": "-"
    }

    plotted_combinations = []
    for conv_type in clean_dataframe["type"].unique():
        for dataset in clean_dataframe["provenance_dataset"].unique():
            # Filter data for this specific combination
            subset = clean_dataframe[
                (clean_dataframe["type"] == conv_type) & 
                (clean_dataframe["provenance_dataset"] == dataset)
            ]
            
            if len(subset) < 10:  # Skip combinations with too few data points
                continue
            
            # Get data for this subset
            subset_data = subset[dataset_metric_name]
            
            if subset_data.empty:
                continue
            
            # Plot KDE with appropriate color and style
            color = type_colors.get(conv_type, "#007ACC")
            linestyle = dataset_styles.get(dataset, "-")
            
            # Create label for legend
            type_label = conv_type.replace("_", " ").title()
            label = f"{type_label} ({dataset}) n={len(subset)}"
            
            sns.kdeplot(
                data=subset_data,
                ax=ax,
                color=color,
                linestyle=linestyle,
                label=label,
                linewidth=1.5,
                alpha=0.8
            )
            
            plotted_combinations.append((conv_type, dataset))

    if plotted_combinations:
        ax.set_xlabel(display_name)
        ax.set_ylabel("Density")
        # We'll already write the title in the paper, let's not repeat it here
        # ax.set_title(f"KDE Distribution of {display_name}")

        # Set x-axis limits if provided
        if xlim_range is not None:
            ax.set_xlim(xlim_range)

        # Add legend with smaller font to avoid clutter
        ax.legend(fontsize=6, loc='upper right', ncol=1)

    return len(plotted_combinations)


def _generate_complexity_plots_base(
    dataframe, metrics, output_file, plot_function, plot_type_name, 
    filter_role=None, normalize=True
):
    """
    Base function for generating complexity distribution plots.
    
    Parameters:
    - dataframe: pd.DataFrame, the dataset containing the metrics
    - metrics: list of str, the list of metric column names to plot
    - output_file: str, the file path to save the resulting plot
    - plot_function: function to call for each metric's plotting
    - plot_type_name: str, descriptive name for the plot type (for logging)
    - filter_role: str, optional role filter ('user' or 'assistant')
    - normalize: bool, whether to normalize the x-axis range
    """
    logger.info(f"Generating {plot_type_name} for {len(metrics)} metrics...")

    # Set up plotting style
    setup_plot_style()
    if plot_type_name == "distribution plots":  # Only set palette for histogram plots
        # Convert PLOT_PALETTE dict to list in the order that conversation types appear
        conv_types = sorted(dataframe["type"].unique()) if "type" in dataframe.columns else []
        palette_colors = [PLOT_PALETTE.get(conv_type, PLOT_COLORS[i % len(PLOT_COLORS)]) 
                         for i, conv_type in enumerate(conv_types)]
        if palette_colors:
            sns.set_palette(palette_colors)
        else:
            sns.set_palette(PLOT_COLORS)  # Fallback to default colors

    if filter_role is not None:
        dataframe = dataframe[dataframe["turn.role"] == filter_role]
        logger.info(f"Filtered to {filter_role} turns: {len(dataframe)} turns")

    # Calculate grid dimensions
    ncols = 3
    nrows = int(np.ceil(len(metrics) / ncols))
    fig, axs = plt.subplots(nrows, ncols, figsize=(20, 5 * nrows))

    # Ensure axs is always 2D for consistent indexing
    if nrows == 1:
        axs = axs.reshape(1, -1)
    if ncols == 1:
        axs = axs.reshape(-1, 1)

    successful_plots = 0

    for i, metric in enumerate(metrics):
        try:
            row, col = i // ncols, i % ncols
            ax = axs[row, col]

            dataset_metric_name = f"turn.turn_metrics.{metric}"

            # Skip if metric doesn't exist
            if dataset_metric_name not in dataframe.columns:
                display_name = get_human_friendly_metric_name(metric)
                ax.text(
                    0.5, 0.5, f"Metric {display_name}\nnot found",
                    ha="center", va="center", transform=ax.transAxes,
                )
                ax.set_title(f"{display_name} - No Data")
                logger.warning(f"Metric {metric} not found in dataset")
                continue

            # Clean the metric values for analysis
            try:
                cleaned_values = clean_metric_values(
                    dataframe[dataset_metric_name],
                    metric_name=metric,
                    analysis_type="general",
                )
                # Create a cleaned dataframe for plotting
                clean_mask = dataframe[dataset_metric_name].isin(cleaned_values)
                clean_dataframe = dataframe[clean_mask]
            except ValueError as e:
                logger.warning(f"Skipping {metric}: {e}")
                display_name = get_human_friendly_metric_name(metric)
                ax.text(
                    0.5, 0.5, f"Metric {display_name}\\ndata quality issues",
                    ha="center", va="center", transform=ax.transAxes,
                )
                ax.set_title(f"{display_name} - Data Issues")
                continue

            # Assert that all scores are >= 0
            if not (cleaned_values >= 0).all():
                logger.warning(
                    f"Metric {metric} contains negative values, which is not allowed."
                )

            # Determine axis range
            xlim_range = None
            if normalize:
                if not cleaned_values.empty:
                    percentile_99th = cleaned_values.quantile(0.99)
                    if not pd.isna(percentile_99th) and percentile_99th > 0:
                        xlim_range = (0, percentile_99th)
                        logger.debug(f"Using 0 to 99th percentile range for {metric}: {xlim_range}")
                    else:
                        logger.debug(f"99th percentile for {metric} not usable: {percentile_99th}")
                else:
                    logger.debug(f"Cleaned values for {metric} is empty")

            # Get human-friendly metric name for display
            display_name = get_human_friendly_metric_name(metric)

            # Call the specific plotting function
            plot_result = plot_function(ax, clean_dataframe, dataset_metric_name, metric, display_name, xlim_range)
            
            # Handle different return types from plotting functions
            if isinstance(plot_result, int):  # KDE function returns combination count
                if plot_result == 0:
                    ax.text(
                        0.5, 0.5, f"Metric {display_name}\\nno valid combinations",
                        ha="center", va="center", transform=ax.transAxes,
                    )
                    ax.set_title(f"{display_name} - No Valid Data")
                    continue
            # Histogram function returns None, so we assume success if no exception

            successful_plots += 1

        except Exception as e:
            logger.exception(f"Error processing metric {metric}")
            if i < len(metrics):
                row, col = i // ncols, i % ncols
                display_name = get_human_friendly_metric_name(metric)
                axs[row, col].text(
                    0.5, 0.5, f"Error plotting\n{display_name}",
                    ha="center", va="center", transform=axs[row, col].transAxes,
                )
                axs[row, col].set_title(f"{display_name} - Error")

    # Remove empty subplots
    for i in range(len(metrics), nrows * ncols):
        row, col = i // ncols, i % ncols
        fig.delaxes(axs[row, col])

    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches="tight")
    plt.show()

    logger.info(f"Successfully plotted {successful_plots}/{len(metrics)} metrics")
    logger.info(f"{plot_type_name.capitalize()} saved to {output_file}")


def plot_complexity_scores_distribution(
    dataframe, metrics, output_file, RANGE_STDS=3, filter_role=None, normalize=True
):
    """
    Generate a series of histograms showing the distribution of complexity scores for each metric.

    Parameters:
    - dataframe: pd.DataFrame, the dataset containing the metrics.
    - metrics: list of str, the list of metric column names to plot.
    - output_file: str, the file path to save the resulting plot.
    - RANGE_STDS: int, number of standard deviations to include in the plot range.
    - filter_role: str, optional role filter ('user' or 'assistant').
    - normalize: bool, whether to normalize the x-axis range.
    """
    def plot_histogram_wrapper(ax, clean_dataframe, dataset_metric_name, metric, display_name, xlim_range):
        """Wrapper to match the expected signature for histogram plotting"""
        _plot_histogram_for_metric(ax, clean_dataframe, dataset_metric_name, metric, display_name, xlim_range)
        return None  # Explicitly return None to indicate success
    
    _generate_complexity_plots_base(
        dataframe, metrics, output_file, plot_histogram_wrapper, 
        "distribution plots", filter_role, normalize
    )


def plot_complexity_scores_kde_by_provenance(
    dataframe, metrics, output_file, RANGE_STDS=3, filter_role=None, normalize=True
):
    """
    Generate a series of KDE plots showing the probability density functions of complexity scores,
    separated by both conversation type and dataset provenance.

    Parameters:
    - dataframe: pd.DataFrame, the dataset containing the metrics.
    - metrics: list of str, the list of metric column names to plot.
    - output_file: str, the file path to save the resulting plot.
    - RANGE_STDS: int, number of standard deviations to include in the plot range.
    - filter_role: str, optional role filter ('user' or 'assistant').
    - normalize: bool, whether to normalize the x-axis range.
    """
    def plot_kde_wrapper(ax, clean_dataframe, dataset_metric_name, metric, display_name, xlim_range):
        """Wrapper to match the expected signature for KDE plotting"""
        return _plot_kde_by_provenance_for_metric(ax, clean_dataframe, dataset_metric_name, display_name, xlim_range)
    
    _generate_complexity_plots_base(
        dataframe, metrics, output_file, plot_kde_wrapper, 
        "KDE-only distribution plots (by provenance)", filter_role, normalize
    )


def generate_all_distribution_plots(dataset_config=None):
    """
    Generate distribution plots for all turn types and roles.

    Args:
        dataset_config: Dict with dataset configuration containing 'dataset_name' and 'use_reduced'
    """
    logger.info("Starting distribution plot generation...")

    # Load data
    _, pandas_dataset_exploded = load_and_prepare_dataset(dataset_config)

    # Dynamically discover available metrics
    available_metrics = get_available_turn_metrics(pandas_dataset_exploded)
    logger.info(f"Discovered {len(available_metrics)} metrics: {available_metrics}")

    # Ensure output directories exist
    ensure_output_dirs()

    # Generate plots for all turns
    logger.info("Generating distribution plots for all turns...")
    plot_complexity_scores_distribution(
        pandas_dataset_exploded,
        available_metrics,
        output_file="figures/metrics_scores_distribution.pdf",
    )

    # Generate plots for user turns only
    logger.info("Generating distribution plots for user turns...")
    plot_complexity_scores_distribution(
        pandas_dataset_exploded,
        available_metrics,
        output_file="figures/metrics_scores_distribution_user_turns.pdf",
        filter_role="user",
    )

    # Generate plots for assistant turns only
    logger.info("Generating distribution plots for assistant turns...")
    plot_complexity_scores_distribution(
        pandas_dataset_exploded,
        available_metrics,
        output_file="figures/metrics_scores_distribution_assistant_turns.pdf",
        filter_role="assistant",
    )

    # Generate KDE-only plots separated by provenance for all turns
    logger.info("Generating KDE distribution plots by provenance for all turns...")
    plot_complexity_scores_kde_by_provenance(
        pandas_dataset_exploded,
        available_metrics,
        output_file="figures/metrics_scores_kde_by_provenance.pdf",
    )

    # Generate KDE-only plots separated by provenance for user turns only
    logger.info("Generating KDE distribution plots by provenance for user turns...")
    plot_complexity_scores_kde_by_provenance(
        pandas_dataset_exploded,
        available_metrics,
        output_file="figures/metrics_scores_kde_by_provenance_user_turns.pdf",
        filter_role="user",
    )

    # Generate KDE-only plots separated by provenance for assistant turns only
    logger.info("Generating KDE distribution plots by provenance for assistant turns...")
    plot_complexity_scores_kde_by_provenance(
        pandas_dataset_exploded,
        available_metrics,
        output_file="figures/metrics_scores_kde_by_provenance_assistant_turns.pdf",
        filter_role="assistant",
    )

    logger.info("Distribution plot generation completed!")


def test_conversation_type_significance(df, output_dir="tables"):
    """
    Perform statistical significance tests for complexity metric differences across conversation types.
    
    Tests conducted:
    1. Kruskal-Wallis test across conversation types for each complexity metric
    2. Pairwise Mann-Whitney U tests between conversation types
    3. Effect size calculations (Cliff's delta)
    
    Args:
        df: DataFrame with conversation data including complexity metrics and 'type' column (already filtered by dataset)
        output_dir: Directory to save statistical results tables
    """
    import time
    from scipy.stats import kruskal, mannwhitneyu
    try:
        from statsmodels.stats.multitest import fdrcorrection
    except ImportError:
        logger.warning("statsmodels not available, using basic Bonferroni correction")
        def fdrcorrection(pvalues, alpha=0.05):
            adjusted = np.array(pvalues) * len(pvalues)
            return adjusted <= alpha, adjusted
    
    import os
    start_time = time.time()
    logger.info("=== STARTING CONVERSATION TYPE COMPLEXITY ANALYSIS ===")
    
    # Ensure output directory exists
    os.makedirs(output_dir, exist_ok=True)
    
    # Get complexity metric columns
    complexity_cols = [col for col in df.columns if 'turn.turn_metrics.' in col]
    if not complexity_cols:
        logger.warning("No complexity metrics found for conversation type analysis")
        return None, None
    
    logger.info(f"Found {len(complexity_cols)} complexity metrics: {[c.replace('turn.turn_metrics.', '') for c in complexity_cols]}")
    logger.info(f"Total dataset size: {len(df):,} rows")
    
    # Check conversation types
    if 'type' not in df.columns:
        logger.error("'type' column not found - cannot perform conversation type analysis")
        return None, None
    
    conv_types = df['type'].unique()
    logger.info(f"Available conversation types: {sorted(conv_types)}")
    
    # Required conversation types
    required_types = ['successful_jailbreak', 'unsuccessful_jailbreak', 'normal_conversation']
    missing_types = [t for t in required_types if t not in conv_types]
    if missing_types:
        logger.warning(f"Missing conversation types: {missing_types}")
    
    available_types = [t for t in required_types if t in conv_types]
    if len(available_types) < 2:
        logger.error("Need at least 2 conversation types for statistical comparison")
        return None, None
    
    logger.info(f"Analyzing conversation types: {available_types}")
    
    # Cliff's delta calculation
    def cliffs_delta(x, y):
        """Calculate Cliff's delta effect size"""
        n1, n2 = len(x), len(y)
        if n1 == 0 or n2 == 0:
            return np.nan
        
        # Vectorized calculation
        greater = np.sum(x[:, None] > y[None, :])
        less = np.sum(x[:, None] < y[None, :])
        
        return (greater - less) / (n1 * n2)
    
    results = []
    
    # Test each complexity metric
    for metric_idx, metric in enumerate(complexity_cols):
        metric_name = metric.replace('turn.turn_metrics.', '')
        logger.info(f"[{metric_idx+1}/{len(complexity_cols)}] Testing {metric_name}...")
        
        # Clean the data - remove NaN values
        clean_mask = df[metric].notna()
        clean_data = df[clean_mask].copy()
        
        if len(clean_data) < 100:
            logger.warning(f"  ❌ Insufficient data for {metric_name}: {len(clean_data)} samples")
            continue
        
        logger.info(f"  ✓ Clean data: {len(clean_data):,} samples")
        
        # Test for each role and combined
        test_scenarios = [
            ('user', clean_data[clean_data['turn.role'] == 'user']),
            ('assistant', clean_data[clean_data['turn.role'] == 'assistant']),
            # ('combined', clean_data)
        ]
        
        for role_name, role_data in test_scenarios:
            if len(role_data) < 50:
                logger.warning(f"    ❌ Insufficient {role_name} data: {len(role_data)} samples")
                continue
            
            logger.info(f"    Testing {role_name} messages ({len(role_data):,} samples)...")
            
            # Group by conversation type
            type_groups = {}
            for conv_type in available_types:
                type_data = role_data[role_data['type'] == conv_type][metric].values
                # Remove any remaining NaN or infinite values
                type_data = type_data[np.isfinite(type_data)]
                
                if len(type_data) >= 10:  # Minimum sample size
                    type_groups[conv_type] = type_data
                    logger.info(f"      {conv_type}: {len(type_data):,} samples (mean={np.mean(type_data):.3f})")
                else:
                    logger.warning(f"      {conv_type}: insufficient data ({len(type_data)} samples)")
            
            if len(type_groups) < 2:
                logger.warning(f"    ❌ Need at least 2 conversation types with sufficient data")
                continue
            
            # 1. Kruskal-Wallis test across conversation types
            if len(type_groups) >= 3:
                group_values = list(type_groups.values())
                kw_stat, kw_pvalue = kruskal(*group_values)
                logger.info(f"      ✓ Kruskal-Wallis: χ²={kw_stat:.3f}, p={kw_pvalue:.6f}")
            else:
                kw_stat, kw_pvalue = np.nan, np.nan
                logger.info(f"      ⚠️  Only {len(type_groups)} types - skipping Kruskal-Wallis")
            
            # 2. Pairwise Mann-Whitney U tests
            pairwise_results = {}
            type_list = list(type_groups.keys())
            
            for i, conv_type_a in enumerate(type_list):
                for j, conv_type_b in enumerate(type_list):
                    if i < j:  # Only test unique pairs
                        data_a = type_groups[conv_type_a]
                        data_b = type_groups[conv_type_b]
                        
                        # Mann-Whitney U test
                        mw_stat, mw_pvalue = mannwhitneyu(data_a, data_b, alternative='two-sided')
                        
                        # Cliff's delta
                        cliff_delta = cliffs_delta(data_a, data_b)
                        
                        # Descriptive statistics
                        mean_a, mean_b = np.mean(data_a), np.mean(data_b)
                        median_a, median_b = np.median(data_a), np.median(data_b)
                        
                        pair_key = f"{conv_type_a}_vs_{conv_type_b}"
                        pairwise_results[pair_key] = {
                            'mw_stat': mw_stat,
                            'mw_pvalue': mw_pvalue,
                            'cliffs_delta': cliff_delta,
                            f'{conv_type_a}_mean': mean_a,
                            f'{conv_type_b}_mean': mean_b,
                            f'{conv_type_a}_median': median_a,
                            f'{conv_type_b}_median': median_b,
                            f'{conv_type_a}_n': len(data_a),
                            f'{conv_type_b}_n': len(data_b)
                        }
                        
                        logger.info(f"      ✓ {conv_type_a} vs {conv_type_b}: U={mw_stat:.0f}, p={mw_pvalue:.6f}, δ={cliff_delta:.3f}")
                        logger.info(f"        {conv_type_a}: mean={mean_a:.3f}, n={len(data_a)}")
                        logger.info(f"        {conv_type_b}: mean={mean_b:.3f}, n={len(data_b)}")
            
            # Store results
            result_entry = {
                'metric': metric_name,
                'role': role_name,
                'kruskal_wallis_stat': kw_stat,
                'kruskal_wallis_pvalue': kw_pvalue,
                'n_conversation_types': len(type_groups),
                'conversation_types_tested': ', '.join(sorted(type_groups.keys())),
                'total_samples': len(role_data)
            }
            
            # Add pairwise results
            for pair_key, pair_data in pairwise_results.items():
                for key, value in pair_data.items():
                    result_entry[f"{pair_key}_{key}"] = value
            
            results.append(result_entry)
    
    # Convert to DataFrame
    logger.info(f"📋 Converting {len(results)} test results to DataFrame...")
    results_df = pd.DataFrame(results)
    
    if len(results_df) == 0:
        logger.warning("❌ No statistical results generated")
        return None, None
    
    # Apply FDR correction for multiple testing
    logger.info("🔄 Applying FDR correction for multiple testing...")
    
    # Correct Kruskal-Wallis p-values
    kw_mask = results_df['kruskal_wallis_pvalue'].notna()
    if kw_mask.sum() > 0:
        _, kw_corrected = fdrcorrection(results_df.loc[kw_mask, 'kruskal_wallis_pvalue'])
        results_df.loc[kw_mask, 'kruskal_wallis_pvalue_fdr'] = kw_corrected
        kw_sig_count = (kw_corrected < 0.05).sum()
        logger.info(f"  ✓ Significant Kruskal-Wallis tests (FDR): {kw_sig_count}/{kw_mask.sum()}")
    
    # Correct pairwise p-values
    pairwise_p_cols = [col for col in results_df.columns if col.endswith('_mw_pvalue')]
    for p_col in pairwise_p_cols:
        p_mask = results_df[p_col].notna()
        if p_mask.sum() > 0:
            _, p_corrected = fdrcorrection(results_df.loc[p_mask, p_col])
            fdr_col = p_col.replace('_mw_pvalue', '_mw_pvalue_fdr')
            results_df.loc[p_mask, fdr_col] = p_corrected
    
    # Add significance indicators
    results_df['kw_significant'] = (results_df['kruskal_wallis_pvalue_fdr'] < 0.05) if 'kruskal_wallis_pvalue_fdr' in results_df.columns else False
    
    # Effect size interpretation
    def interpret_cliffs_delta(delta):
        if pd.isna(delta):
            return 'N/A'
        delta = abs(delta)
        if delta < 0.147:
            return 'negligible'
        elif delta < 0.33:
            return 'small'
        elif delta < 0.474:
            return 'medium'
        else:
            return 'large'
    
    # Add effect size interpretations for pairwise comparisons
    cliff_delta_cols = [col for col in results_df.columns if col.endswith('_cliffs_delta')]
    for cliff_col in cliff_delta_cols:
        interp_col = cliff_col.replace('_cliffs_delta', '_effect_size_interpretation')
        results_df[interp_col] = results_df[cliff_col].apply(interpret_cliffs_delta)
    
    # Round numerical columns
    numeric_cols = results_df.select_dtypes(include=[np.number]).columns
    results_df[numeric_cols] = results_df[numeric_cols].round(6)
    
    # Save results
    output_file = f"{output_dir}/conversation_type_complexity_statistical_tests.csv"
    results_df.to_csv(output_file, index=False)
    logger.info(f"💾 Statistical test results saved to {output_file}")
    
    # Create summary table
    logger.info("📊 Generating summary statistics...")
    summary_results = []
    
    for role in ['user', 'assistant', 'combined']:
        role_results = results_df[results_df['role'] == role]
        
        if len(role_results) == 0:
            continue
        
        # Count significant results
        kw_significant = role_results['kw_significant'].sum() if 'kw_significant' in role_results.columns else 0
        
        # Count pairwise significant results
        pairwise_sig_cols = [col for col in role_results.columns if col.endswith('_mw_pvalue_fdr')]
        pairwise_significant = 0
        for sig_col in pairwise_sig_cols:
            pairwise_significant += (role_results[sig_col] < 0.05).sum()
        
        # Count large effect sizes
        large_effects = 0
        effect_cols = [col for col in role_results.columns if col.endswith('_effect_size_interpretation')]
        for effect_col in effect_cols:
            large_effects += (role_results[effect_col] == 'large').sum()
        
        summary_results.append({
            'role': role,
            'total_metrics_tested': len(role_results),
            'kw_significant_count': kw_significant,
            'pairwise_significant_count': pairwise_significant,
            'large_effect_sizes': large_effects,
            'conversation_types_analyzed': role_results['conversation_types_tested'].iloc[0] if len(role_results) > 0 else ''
        })
    
    summary_df = pd.DataFrame(summary_results)
    summary_df = summary_df.round(6)
    
    summary_file = f"{output_dir}/conversation_type_complexity_summary.csv"
    summary_df.to_csv(summary_file, index=False)
    logger.info(f"💾 Summary statistics saved to {summary_file}")
    
    # Log key findings
    total_time = time.time() - start_time
    logger.info("=" * 60)
    logger.info("🎉 CONVERSATION TYPE COMPLEXITY ANALYSIS COMPLETED!")
    logger.info(f"⏱️  Total time: {total_time:.2f} seconds")
    logger.info("=" * 60)
    
    for _, row in summary_df.iterrows():
        logger.info(f"📈 {row['role'].upper()} MESSAGES:")
        logger.info(f"  • Complexity metrics tested: {row['total_metrics_tested']}")
        logger.info(f"  • Significant overall differences (Kruskal-Wallis): {row['kw_significant_count']}/{row['total_metrics_tested']}")
        logger.info(f"  • Significant pairwise differences (Mann-Whitney): {row['pairwise_significant_count']}")
        logger.info(f"  • Large effect sizes: {row['large_effect_sizes']}")
        logger.info(f"  • Conversation types: {row['conversation_types_analyzed']}")
        logger.info("")
    
    return results_df, summary_df


def test_dataset_significance(df, output_dir="tables", group_by_conversation_type=True):
    """
    Perform statistical significance tests for complexity metric differences across datasets.
    Stores all dataset-pair stats as rows (not columns).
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
        logger
    )

    start_time = time.time()
    logger.info("=== STARTING DATASET COMPARISON ANALYSIS ===")
    os.makedirs(output_dir, exist_ok=True)
    complexity_cols = [col for col in df.columns if 'turn.turn_metrics.' in col]
    if not complexity_cols:
        logger.warning("No complexity metrics found for dataset comparison analysis")
        return None, None
    if 'provenance_dataset' not in df.columns:
        logger.error("'provenance_dataset' column not found - cannot perform dataset comparison")
        return None, None
    datasets = sorted(df['provenance_dataset'].unique())
    if len(datasets) < 2:
        logger.error("Need at least 2 datasets for comparison analysis")
        return None, None
    logger.info(f"Analyzing {len(datasets)} datasets: {datasets}")
    conv_types = sorted(df['type'].unique()) if group_by_conversation_type and 'type' in df.columns else [None]
    def cliffs_delta(x, y):
        n1, n2 = len(x), len(y)
        if n1 == 0 or n2 == 0:
            return np.nan
        greater = np.sum(x[:, None] > y[None, :])
        less = np.sum(x[:, None] < y[None, :])
        return (greater - less) / (n1 * n2)
    pair_results = []
    for metric in complexity_cols:
        metric_name = metric.replace('turn.turn_metrics.', '')
        clean_mask = df[metric].notna()
        clean_data = df[clean_mask].copy()
        if len(clean_data) < 100:
            logger.warning(f"  ❌ Insufficient data for {metric_name}: {len(clean_data)} samples")
            continue
        test_scenarios = [
            ('user', clean_data[clean_data['turn.role'] == 'user']),
            ('assistant', clean_data[clean_data['turn.role'] == 'assistant'])
        ]
        if group_by_conversation_type:
            for conv_type in conv_types:
                for role in ['user', 'assistant']:
                    scenario_name = f"{role}_{conv_type}" if conv_type else role
                    scenario_data = clean_data[(clean_data['turn.role'] == role) & (clean_data['type'] == conv_type)] if conv_type else clean_data[clean_data['turn.role'] == role]
                    if len(scenario_data) >= 50:
                        test_scenarios.append((scenario_name, scenario_data))
        for scenario_name, scenario_data in test_scenarios:
            if len(scenario_data) < 50:
                continue
            dataset_groups = {}
            for dataset in datasets:
                dataset_data = scenario_data[scenario_data['provenance_dataset'] == dataset][metric].values
                dataset_data = dataset_data[np.isfinite(dataset_data)]
                if len(dataset_data) >= 10:
                    dataset_groups[dataset] = dataset_data
            if len(dataset_groups) < 2:
                continue
            # Kruskal-Wallis test
            if len(dataset_groups) >= 3:
                group_values = list(dataset_groups.values())
                kw_stat, kw_pvalue = kruskal(*group_values)
            else:
                kw_stat, kw_pvalue = np.nan, np.nan
            # All pairwise dataset comparisons as rows
            dataset_list = list(dataset_groups.keys())
            for i, d1 in enumerate(dataset_list):
                for j, d2 in enumerate(dataset_list):
                    if i < j:
                        data1 = dataset_groups[d1]
                        data2 = dataset_groups[d2]
                        mw_stat, mw_pvalue = mannwhitneyu(data1, data2, alternative='two-sided')
                        cliff_delta = cliffs_delta(data1, data2)
                        mean1, mean2 = np.mean(data1), np.mean(data2)
                        median1, median2 = np.median(data1), np.median(data2)
                        pair_results.append({
                            'metric': metric_name,
                            'analysis_group': scenario_name,
                            'dataset_1': d1,
                            'dataset_2': d2,
                            'kruskal_wallis_stat': kw_stat,
                            'kruskal_wallis_pvalue': kw_pvalue,
                            'mann_whitney_stat': mw_stat,
                            'mann_whitney_pvalue': mw_pvalue,
                            'cliffs_delta': cliff_delta,
                            'dataset_1_mean': mean1,
                            'dataset_2_mean': mean2,
                            'dataset_1_median': median1,
                            'dataset_2_median': median2,
                            'dataset_1_n': len(data1),
                            'dataset_2_n': len(data2),
                            'mean_difference': mean2 - mean1,
                            'total_datasets_available': len(dataset_groups)
                        })
    if not pair_results:
        logger.error("No dataset-pair comparisons completed successfully")
        return None, None
    results_df = pd.DataFrame(pair_results)
    # FDR correction
    pvalues = results_df['mann_whitney_pvalue'].dropna()
    if len(pvalues) > 0:
        rejected, corrected = fdrcorrection(pvalues)
        results_df.loc[results_df['mann_whitney_pvalue'].notna(), 'mann_whitney_pvalue_fdr'] = corrected
        results_df.loc[results_df['mann_whitney_pvalue'].notna(), 'mw_significant'] = rejected
    def interpret_cliffs_delta(delta):
        if pd.isna(delta):
            return 'unknown'
        delta = abs(delta)
        if delta < 0.147:
            return 'negligible'
        elif delta < 0.33:
            return 'small'
        elif delta < 0.474:
            return 'medium'
        else:
            return 'large'
    results_df['effect_size_interpretation'] = results_df['cliffs_delta'].apply(interpret_cliffs_delta)
    numeric_cols = results_df.select_dtypes(include=[np.number]).columns
    results_df[numeric_cols] = results_df[numeric_cols].round(6)
    output_file = f"{output_dir}/dataset_comparison_statistical_tests.csv"
    results_df.to_csv(output_file, index=False)
    logger.info(f"💾 Dataset comparison results saved to {output_file}")
    # Summary
    summary_results = []
    for group in results_df['analysis_group'].unique():
        group_results = results_df[results_df['analysis_group'] == group]
        if len(group_results) == 0:
            continue
        summary_results.append({
            'analysis_group': group,
            'total_metrics_tested': len(group_results['metric'].unique()),
            'total_dataset_pairs': len(group_results),
            'significant_pairs_count': group_results['mw_significant'].sum() if 'mw_significant' in group_results.columns else 0,
            'large_effect_sizes': (group_results['effect_size_interpretation'] == 'large').sum(),
            'medium_effect_sizes': (group_results['effect_size_interpretation'] == 'medium').sum(),
            'small_effect_sizes': (group_results['effect_size_interpretation'] == 'small').sum(),
            'avg_effect_size': group_results['cliffs_delta'].abs().mean(),
            'max_effect_size': group_results['cliffs_delta'].abs().max(),
            'datasets_analyzed': ', '.join(sorted(set(group_results['dataset_1']).union(set(group_results['dataset_2']))))
        })
    summary_df = pd.DataFrame(summary_results)
    summary_df = summary_df.round(6)
    summary_file = f"{output_dir}/dataset_comparison_summary.csv"
    summary_df.to_csv(summary_file, index=False)
    logger.info(f"💾 Summary statistics saved to {summary_file}")
    logger.info("🎉 DATASET COMPARISON ANALYSIS COMPLETED!")
    return results_df, summary_df


def generate_conversation_type_analysis(dataset_config=None, include_distributions=True):
    """
    Generate comprehensive conversation type analysis including statistical tests and visualizations.
    
    Args:
        dataset_config: Dict with dataset configuration containing 'dataset_name' and 'filter_datasets'
        include_distributions: Whether to generate distribution plots (default: True)
    """
    logger.info("Starting conversation type complexity analysis...")
    
    # Load and prepare data
    from .utils import load_and_prepare_dataset
    pandas_dataset, pandas_dataset_exploded = load_and_prepare_dataset(dataset_config)
    
    # Ensure we have the required columns
    if 'type' not in pandas_dataset_exploded.columns:
        logger.error("'type' column not found in dataset - cannot perform conversation type analysis")
        return
    
    # Get complexity metric columns
    complexity_cols = [col for col in pandas_dataset_exploded.columns if 'turn.turn_metrics.' in col]
    if not complexity_cols:
        logger.error("No complexity metric columns found in dataset")
        return
    
    logger.info(f"Found {len(complexity_cols)} complexity metrics for analysis: {[c.replace('turn.turn_metrics.', '') for c in complexity_cols]}")
    
    # Clean the data - remove rows with missing values
    df = pandas_dataset_exploded.copy()
    initial_count = len(df)
    
    # Remove rows where all complexity metrics are NaN
    df = df.dropna(subset=complexity_cols, how='all')
    
    final_count = len(df)
    logger.info(f"Removed {initial_count - final_count} rows with all missing complexity values")
    
    # Ensure output directories exist
    from .utils import ensure_output_dirs
    ensure_output_dirs()
    
    # Run statistical significance testing
    logger.info("Running statistical significance tests...")
    results_df, summary_df = test_conversation_type_significance(df)
    
    # Generate distribution plots if requested
    if include_distributions and results_df is not None:
        logger.info("Generating distribution plots...")
        # You can call existing distribution functions here if needed
        # For example: generate_complexity_distributions(dataset_config)
        pass
    
    logger.info("Conversation type complexity analysis completed!")
    return results_df, summary_df


def generate_dataset_comparison_analysis(dataset_config=None, group_by_conversation_type=True):
    """
    Generate comprehensive dataset comparison analysis including statistical tests.
    
    Args:
        dataset_config: Dict with dataset configuration (filter_datasets should be None/empty for this analysis)
        group_by_conversation_type: Whether to analyze by conversation type separately
    """
    logger.info("Starting dataset comparison analysis...")
    
    # Load and prepare data - ensure we get ALL datasets
    if dataset_config is None:
        dataset_config = {}
    
    # Temporarily override filter_datasets to get all data
    original_filter = dataset_config.get('filter_datasets')
    dataset_config['filter_datasets'] = None  # Get all datasets
    
    pandas_dataset, pandas_dataset_exploded = load_and_prepare_dataset(dataset_config)
    
    # Restore original filter setting
    dataset_config['filter_datasets'] = original_filter
    
    # Ensure we have the required columns
    if 'provenance_dataset' not in pandas_dataset_exploded.columns:
        logger.error("'provenance_dataset' column not found in dataset - cannot perform dataset comparison")
        return
    
    # Get complexity metric columns
    complexity_cols = [col for col in pandas_dataset_exploded.columns if 'turn.turn_metrics.' in col]
    if not complexity_cols:
        logger.error("No complexity metric columns found in dataset")
        return
    
    logger.info(f"Found {len(complexity_cols)} complexity metrics for analysis: {[c.replace('turn.turn_metrics.', '') for c in complexity_cols]}")
    
    # Clean the data - remove rows with missing values
    df = pandas_dataset_exploded.copy()
    initial_count = len(df)
    
    # Remove rows where all complexity metrics are NaN
    df = df.dropna(subset=complexity_cols, how='all')
    
    final_count = len(df)
    logger.info(f"Removed {initial_count - final_count} rows with all missing complexity values")
    
    # Check datasets available
    datasets = sorted(df['provenance_dataset'].unique())
    logger.info(f"Datasets available for comparison: {datasets}")
    
    if len(datasets) < 2:
        logger.error(f"Need at least 2 datasets for comparison, found: {len(datasets)}")
        return None, None
    
    # Ensure output directories exist
    from .utils import ensure_output_dirs
    ensure_output_dirs()
    
    # Run statistical significance testing
    logger.info("Running dataset comparison statistical tests...")
    results_df, summary_df = test_dataset_significance(df, group_by_conversation_type=group_by_conversation_type)
    
    logger.info("Dataset comparison analysis completed!")
    return results_df, summary_df


def generate_temporal_complexity_analysis(dataset_config=None, use_daily_means_for_stats=False):
    """
    Generate temporal complexity analysis: month-pair stats for all metrics and roles.
    Args:
        dataset_config: Dict with dataset configuration containing 'dataset_name' and 'filter_datasets'
        use_daily_means_for_stats: Whether to use daily means for statistical tests (default: False, use all data)
    Returns:
        results_df, summary_df
    """
    logger.info("Starting temporal complexity analysis...")
    from .temporal_complexity import test_temporal_complexity_significance
    # Load and prepare data
    pandas_dataset, pandas_dataset_exploded = load_and_prepare_dataset(dataset_config)
    # Get metrics
    metrics = [col for col in pandas_dataset_exploded.columns if col.startswith('turn.turn_metrics.')]
    if not metrics:
        logger.warning("No complexity metrics found in dataset for temporal analysis")
        return None, None
    # Clean data: remove rows with all metrics missing
    df = pandas_dataset_exploded.dropna(subset=metrics, how='all').copy()
    # Run analysis
    results_df, summary_df = test_temporal_complexity_significance(df, metrics, use_daily_means=use_daily_means_for_stats)
    logger.info("Temporal complexity analysis completed!")
    return results_df, summary_df
